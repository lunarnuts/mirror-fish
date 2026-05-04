"""Round controller — orchestrates synchronous round execution.

The RoundController is the simulation clock. Each round:
1. Generate tiered WorkItems (key + crowd batches)
2. Push to global queue
3. Await asyncio.Event signaling all results collected
4. Parse responses into Opinions
5. Write round markdown file
6. Return RoundState snapshot

Round synchronization uses asyncio.Event + result counter — no polling.
"""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

from mirrorfish.engine.output_parser import (
    ParsedResponse,
    parse_agent_response,
    parse_batch_response,
)
from mirrorfish.models import Opinion, RoundState, WorkItem

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.engine.context_builder import ContextBuilder
    from mirrorfish.engine.pool import WorkerPool
    from mirrorfish.engine.queue import GlobalQueue
    from mirrorfish.engine.stop_signal import StopSignal
    from mirrorfish.models import AgentPersona
    from mirrorfish.providers.base import LLMResponse

logger = logging.getLogger(__name__)


class RoundController:
    """Orchestrates simulation rounds with tiered task generation and event-based synchronization.

    Usage::

        controller = RoundController(config, queue, pool, context_builder, personas)
        states = await controller.run_simulation(max_rounds=5)

    The controller owns the round lifecycle:
    - Generates WorkItems per round (key agents individual, crowd agents batched)
    - Pushes to queue and awaits completion via asyncio.Event
    - Parses LLM responses into structured Opinions
    - Writes round markdown files to disk
    - Tracks RoundState history for downstream convergence detection
    """

    def __init__(
        self,
        config: SimulationConfig,
        queue: GlobalQueue,
        pool: WorkerPool,
        context_builder: ContextBuilder,
        personas: dict[str, AgentPersona],
        stop_signal: StopSignal | None = None,
    ) -> None:
        self._config = config
        self._queue = queue
        self._pool = pool
        self._context_builder = context_builder
        self._personas = personas
        self._stop_signal = stop_signal

        # Round synchronization state (reset per round)
        self._round_event: asyncio.Event = asyncio.Event()
        self._results: list[tuple[WorkItem, LLMResponse]] = []
        self._expected_count: int = 0

        # Cumulative state
        self._round_states: list[RoundState] = []

        # Per-round influences (populated after each round)
        self._last_influences: dict[str, list[str]] = {}

    @property
    def round_states(self) -> list[RoundState]:
        """Completed round states — inspectable for convergence/debugging."""
        return list(self._round_states)

    @property
    def stop_reason(self) -> str | None:
        """Why the simulation stopped, or None if no stop_signal was injected."""
        if self._stop_signal is None:
            return None
        return self._stop_signal.stop_reason

    @property
    def last_influences(self) -> dict[str, list[str]]:
        """Per-agent influence lists from the most recent round.

        Mapping of agent_id → list of agent IDs they reported as influences.
        Empty dict before the first round completes.
        """
        return dict(self._last_influences)

    # ------------------------------------------------------------------
    # Result callback (passed to WorkerPool)
    # ------------------------------------------------------------------

    async def result_callback(self, work_item: WorkItem, response: LLMResponse) -> None:
        """Collect a result and signal round completion when all expected results arrive.

        This method is the ResultCallback passed to the WorkerPool. It
        appends the (work_item, response) tuple to the results list and
        sets the asyncio.Event when the count matches expected.
        """
        self._results.append((work_item, response))
        received = len(self._results)

        logger.debug(
            "Result received: %s (%d/%d)",
            work_item.id,
            received,
            self._expected_count,
        )

        if received >= self._expected_count:
            self._round_event.set()

    # ------------------------------------------------------------------
    # Task generation
    # ------------------------------------------------------------------

    def _generate_round_tasks(self, round_number: int) -> list[WorkItem]:
        """Generate tiered WorkItems for a round.

        Key agents: 1 WorkItem per agent, task_type='key', priority=1.
        Crowd agents: batched into groups of crowd_batch_size, task_type='crowd', priority=0.

        Returns:
            List of WorkItems to push to the queue.
        """
        items: list[WorkItem] = []
        all_ids = list(self._personas.keys())

        # Separate key and crowd agent IDs
        key_ids = all_ids[: self._config.key_agent_count]
        crowd_ids = all_ids[self._config.key_agent_count :]

        # Key agent tasks — one per agent
        for agent_id in key_ids:
            items.append(
                WorkItem(
                    id=f"r{round_number:03d}-key-{agent_id}",
                    agent_id=agent_id,
                    round_number=round_number,
                    task_type="key",
                    priority=1,
                    payload={"agent_id": agent_id},
                )
            )

        # Crowd agent tasks — batched
        batch_size = self._config.crowd_batch_size
        for batch_idx in range(0, len(crowd_ids), batch_size):
            batch = crowd_ids[batch_idx : batch_idx + batch_size]
            # Use first agent in batch as the work item agent_id
            items.append(
                WorkItem(
                    id=f"r{round_number:03d}-crowd-batch-{batch_idx // batch_size}",
                    agent_id=batch[0],
                    round_number=round_number,
                    task_type="crowd",
                    priority=0,
                    payload={"agent_ids": batch},
                )
            )

        key_count = len(key_ids)
        crowd_batch_count = math.ceil(len(crowd_ids) / batch_size) if crowd_ids else 0

        logger.info(
            "Round %d task generation: key_count=%d, crowd_batch_count=%d, total=%d",
            round_number,
            key_count,
            crowd_batch_count,
            len(items),
        )

        return items

    # ------------------------------------------------------------------
    # Round execution
    # ------------------------------------------------------------------

    async def run_round(self, round_number: int) -> RoundState:
        """Execute a single simulation round.

        1. Generate tasks
        2. Push to queue
        3. Await completion event
        4. Parse responses into opinions
        5. Write round markdown file
        6. Return RoundState

        Args:
            round_number: 1-indexed round number.

        Returns:
            RoundState snapshot for this round.
        """
        logger.info("Round %d starting", round_number)

        # Reset synchronization state
        self._round_event.clear()
        self._results = []

        # Generate and push tasks
        tasks = self._generate_round_tasks(round_number)
        self._expected_count = len(tasks)

        if self._expected_count == 0:
            logger.warning("Round %d has no tasks — skipping", round_number)
            state = RoundState(
                round_number=round_number,
                completed_tasks=0,
                total_tasks=0,
                opinions={},
            )
            self._round_states.append(state)
            return state

        await self._queue.push_batch(tasks)

        # Await all results
        await self._round_event.wait()

        # Parse responses
        opinions, influences = self._process_results()

        # Store influences for external access
        self._last_influences = influences

        # Write round file
        self._write_round_file(round_number, opinions)

        # Build state
        state = RoundState(
            round_number=round_number,
            completed_tasks=len(self._results),
            total_tasks=self._expected_count,
            opinions=opinions,
        )

        # Verify task count matches
        if state.completed_tasks != state.total_tasks:
            logger.error(
                "Round %d: expected %d results, received %d",
                round_number,
                state.total_tasks,
                state.completed_tasks,
            )

        self._round_states.append(state)
        logger.info(
            "Round %d complete: %d tasks, %d opinions",
            round_number,
            state.completed_tasks,
            len(opinions),
        )

        return state

    def _process_results(self) -> tuple[dict[str, Opinion], dict[str, list[str]]]:
        """Parse all collected results into agent_id → Opinion mapping and influences.

        Returns:
            Tuple of (opinions dict, influences dict) where influences maps
            agent_id → list of agent IDs they reported as influences.
        """
        opinions: dict[str, Opinion] = {}
        influences: dict[str, list[str]] = {}

        for work_item, response in self._results:
            if work_item.task_type == "key":
                parsed = parse_agent_response(response.content)
                agent_id = work_item.payload["agent_id"]
                opinions[agent_id] = parsed.opinion
                if parsed.influences:
                    influences[agent_id] = parsed.influences
            elif work_item.task_type == "crowd":
                # Batch response — parse multiple agents
                batch_results = parse_batch_response(response.content)
                for agent_id, parsed in batch_results.items():
                    opinions[agent_id] = parsed.opinion
                    if parsed.influences:
                        influences[agent_id] = parsed.influences

                # If batch parsing found nothing, create fallback opinions
                if not batch_results:
                    agent_ids = work_item.payload.get("agent_ids", [])
                    fallback_parsed = parse_agent_response(response.content)
                    for agent_id in agent_ids:
                        opinions[agent_id] = fallback_parsed.opinion
                        if fallback_parsed.influences:
                            influences[agent_id] = fallback_parsed.influences

        return opinions, influences

    # ------------------------------------------------------------------
    # Round file output
    # ------------------------------------------------------------------

    def _write_round_file(self, round_number: int, opinions: dict[str, Opinion]) -> None:
        """Write structured markdown file for a completed round.

        Output: {config.output_dir}/rounds/round-{N:03d}.md
        """
        output_dir = Path(self._config.output_dir) / "rounds"
        output_dir.mkdir(parents=True, exist_ok=True)

        filepath = output_dir / f"round-{round_number:03d}.md"

        lines: list[str] = [
            f"# Round {round_number}",
            "",
            f"**Tasks completed:** {len(self._results)}/{self._expected_count}",
            f"**Opinions collected:** {len(opinions)}",
            "",
        ]

        # Key agent responses
        all_ids = list(self._personas.keys())
        key_ids = set(all_ids[: self._config.key_agent_count])

        key_opinions = {k: v for k, v in opinions.items() if k in key_ids}
        crowd_opinions = {k: v for k, v in opinions.items() if k not in key_ids}

        if key_opinions:
            lines.append("## Key Agent Responses")
            lines.append("")
            for agent_id, opinion in sorted(key_opinions.items()):
                persona = self._personas.get(agent_id)
                name = persona.name if persona else agent_id
                lines.append(f"### {name} ({agent_id})")
                lines.append(f"- **Position:** {opinion.position}")
                lines.append(f"- **Confidence:** {opinion.confidence:.2f}")
                lines.append(f"- **Reasoning:** {opinion.reasoning}")
                lines.append("")

        if crowd_opinions:
            lines.append("## Crowd Agent Summaries")
            lines.append("")
            lines.append(f"*{len(crowd_opinions)} crowd agents responded.*")
            lines.append("")
            for agent_id, opinion in sorted(crowd_opinions.items()):
                lines.append(f"- **{agent_id}:** {opinion.position} (confidence: {opinion.confidence:.2f})")
            lines.append("")

        # World state narrative (stub — S04 will provide memory-backed state)
        lines.append("## World State")
        lines.append("")
        if self._round_states:
            lines.append(f"*{len(self._round_states)} prior rounds completed.*")
        else:
            lines.append("*Initial round — no prior state.*")
        lines.append("")

        filepath.write_text("\n".join(lines), encoding="utf-8")
        logger.debug("Round file written: %s", filepath)

    # ------------------------------------------------------------------
    # Simulation loop
    # ------------------------------------------------------------------

    async def run_simulation(self, max_rounds: int | None = None) -> list[RoundState]:
        """Run the full simulation loop.

        Starts the pool, executes rounds until max_rounds or should_stop(),
        then stops the pool.

        Args:
            max_rounds: Maximum rounds to execute. Defaults to config.max_rounds.

        Returns:
            List of RoundState snapshots for all completed rounds.
        """
        rounds = max_rounds if max_rounds is not None else self._config.max_rounds
        logger.info("Starting simulation: max_rounds=%d", rounds)

        await self._pool.start()
        try:
            for round_number in range(1, rounds + 1):
                state = await self.run_round(round_number)
                if self._should_stop(state):
                    logger.info("Simulation stopping early at round %d", round_number)
                    break
        finally:
            await self._pool.stop()

        logger.info(
            "Simulation complete: %d rounds executed", len(self._round_states)
        )
        return list(self._round_states)

    def _should_stop(self, state: RoundState) -> bool:
        """Check whether the simulation should stop early.

        Delegates to the injected StopSignal if present. When no
        stop_signal is provided (backward-compatible default), returns False.
        """
        if self._stop_signal is not None:
            return self._stop_signal.should_stop(state)
        return False
