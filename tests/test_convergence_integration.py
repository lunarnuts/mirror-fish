"""Integration test: convergence-based early stop + round cap fallback.

Proves the full S05 slice contract:
- StopSignal + ConvergenceDetector produce early halt when opinions converge
- Simulation runs to round cap when no convergence occurs
- Stability counter resets on disagreement rounds
- convergence_score is populated on every RoundState when StopSignal is injected

Requirements validated: R009 (convergence detection), R006 (round-synchronous).
"""

from __future__ import annotations

import asyncio
import math

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.convergence import ConvergenceDetector
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.engine.stop_signal import StopSignal
from mirrorfish.models import AgentPersona, Opinion
from mirrorfish.providers.base import LLMResponse
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

KEY_AGENT_IDS = [f"key-{i}" for i in range(1, 6)]
CROWD_AGENT_IDS = [f"crowd-{i}" for i in range(1, 6)]
ALL_AGENT_IDS = KEY_AGENT_IDS + CROWD_AGENT_IDS


def _make_persona(agent_id: str, role: str) -> AgentPersona:
    return AgentPersona(
        id=agent_id,
        name=f"Agent {agent_id}",
        role=role,
        background=f"Background for {agent_id}",
        traits=["analytical", "pragmatic"],
        initial_opinion=Opinion(
            position="neutral",
            confidence=0.5,
            reasoning="Starting position",
        ),
    )


def _build_personas() -> dict[str, AgentPersona]:
    personas: dict[str, AgentPersona] = {}
    for aid in KEY_AGENT_IDS:
        personas[aid] = _make_persona(aid, "key opinion leader")
    for aid in CROWD_AGENT_IDS:
        personas[aid] = _make_persona(aid, "crowd participant")
    return personas


class ConvergenceMockProvider(MockProvider):
    """MockProvider that returns controllable per-round opinion positions.

    Accepts a round_positions_fn: callable(agent_id, round_number) -> str
    that determines the OPINION position returned for each agent in each round.
    """

    def __init__(self, round_positions_fn):
        super().__init__()
        self._round_positions_fn = round_positions_fn

    def _structured_response(self, agent_id: str, round_number: int) -> str:
        position = self._round_positions_fn(agent_id, round_number)
        return (
            f"OPINION: {position}\n"
            f"CONFIDENCE: 0.75\n"
            f"REASONING: Analysis for round {round_number}\n"
            f"INFLUENCES: none\n"
            f"SPEECH: I believe this based on evidence"
        )

    def _batch_response(self, agent_ids: list[str], round_number: int) -> str:
        blocks: list[str] = []
        for aid in agent_ids:
            position = self._round_positions_fn(aid, round_number)
            blocks.append(
                f"AGENT:{aid}\n"
                f"OPINION: {position}\n"
                f"CONFIDENCE: 0.75\n"
                f"REASONING: Analysis for round {round_number}\n"
                f"INFLUENCES: none\n"
                f"SPEECH: I agree with this direction"
            )
        return "\n\n".join(blocks)

    async def generate(self, task):
        self.calls.append(task)

        work_item = task.work_item
        if work_item.task_type == "key":
            content = self._structured_response(work_item.agent_id, work_item.round_number)
        else:
            agent_ids = work_item.payload.get("agent_ids", [work_item.agent_id])
            content = self._batch_response(agent_ids, work_item.round_number)

        return LLMResponse(
            content=content,
            model="mock-convergence-v1",
            input_tokens=50,
            output_tokens=30,
            latency_ms=0.0,
            raw_response=None,
        )


# ---------------------------------------------------------------------------
# Controller builder
# ---------------------------------------------------------------------------


def _build_controller(
    config: SimulationConfig,
    personas: dict[str, AgentPersona],
    provider: ConvergenceMockProvider,
    stop_signal: StopSignal,
) -> RoundController:
    """Construct the full component stack with StopSignal injection."""
    queue = GlobalQueue()

    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state="Should the city invest in a new public transit system?",
        key_agent_ids=KEY_AGENT_IDS,
        all_agent_ids=ALL_AGENT_IDS,
    )

    pool = WorkerPool(
        config=config,
        queue=queue,
        provider=provider,
        task_resolver=context_builder.as_task_resolver(),
        result_callback=lambda wi, resp: asyncio.ensure_future(asyncio.sleep(0)),
    )

    controller = RoundController(
        config=config,
        queue=queue,
        pool=pool,
        context_builder=context_builder,
        personas=personas,
        stop_signal=stop_signal,
    )

    pool._result_callback = controller.result_callback

    return controller


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def personas():
    return _build_personas()


@pytest.fixture
def config(tmp_path):
    return SimulationConfig(
        provider="mock",
        max_concurrency=3,
        max_rounds=10,
        key_agent_count=5,
        crowd_agent_count=5,
        crowd_batch_size=5,
        output_dir=str(tmp_path),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_simulation_stops_on_convergence(config, personas, tmp_path):
    """10 agents all return identical positions every round → convergence at round 3."""
    # All agents say the same thing every round → largest cluster = 100% > 35%
    provider = ConvergenceMockProvider(
        round_positions_fn=lambda agent_id, round_number: "supports the proposal"
    )

    detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
    stop_signal = StopSignal(convergence_detector=detector, max_rounds=10)

    config_updated = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_updated, personas, provider, stop_signal)

    states = await controller.run_simulation(max_rounds=10)

    # Converges after 3 consecutive rounds meeting threshold
    assert len(states) == 3, f"Expected 3 rounds, got {len(states)}"
    assert controller.stop_reason == "convergence"

    # All rounds should have convergence_score > 0
    for state in states:
        assert state.convergence_score is not None
        assert state.convergence_score > 0


@pytest.mark.asyncio
async def test_simulation_runs_to_cap_without_convergence(config, personas, tmp_path):
    """Each agent returns a unique position → no cluster reaches 35% → runs to cap."""
    # Unique position per agent → each cluster has 1/10 = 10% < 35%
    provider = ConvergenceMockProvider(
        round_positions_fn=lambda agent_id, round_number: f"position-{agent_id}"
    )

    detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
    stop_signal = StopSignal(convergence_detector=detector, max_rounds=5)

    config_updated = config.model_copy(update={"output_dir": str(tmp_path), "max_rounds": 5})
    controller = _build_controller(config_updated, personas, provider, stop_signal)

    states = await controller.run_simulation(max_rounds=5)

    # Runs all 5 rounds — no convergence
    assert len(states) == 5, f"Expected 5 rounds, got {len(states)}"
    assert controller.stop_reason == "round_cap"


@pytest.mark.asyncio
async def test_convergence_resets_on_disagreement(config, personas, tmp_path):
    """Converging r1-2, divergent r3, converging r4-6 → convergence at round 6."""

    def position_fn(agent_id: str, round_number: int) -> str:
        if round_number == 3:
            # Divergent: each agent gets unique position
            return f"unique-position-{agent_id}"
        else:
            # Converging: all agents agree
            return "supports the proposal"

    provider = ConvergenceMockProvider(round_positions_fn=position_fn)

    detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
    stop_signal = StopSignal(convergence_detector=detector, max_rounds=10)

    config_updated = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_updated, personas, provider, stop_signal)

    states = await controller.run_simulation(max_rounds=10)

    # Round 1: converges (count=1), Round 2: converges (count=2),
    # Round 3: diverges (count=0 reset), Round 4: converges (count=1),
    # Round 5: converges (count=2), Round 6: converges (count=3 → STOP)
    assert len(states) == 6, f"Expected 6 rounds, got {len(states)}"
    assert controller.stop_reason == "convergence"


@pytest.mark.asyncio
async def test_convergence_score_populated_every_round(config, personas, tmp_path):
    """Every RoundState has convergence_score != None when StopSignal is used."""
    # Run 3 rounds with unique positions (won't converge, but score is still set)
    provider = ConvergenceMockProvider(
        round_positions_fn=lambda agent_id, round_number: f"position-{agent_id}"
    )

    detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
    stop_signal = StopSignal(convergence_detector=detector, max_rounds=3)

    config_updated = config.model_copy(update={"output_dir": str(tmp_path), "max_rounds": 3})
    controller = _build_controller(config_updated, personas, provider, stop_signal)

    states = await controller.run_simulation(max_rounds=3)

    assert len(states) == 3
    for state in states:
        assert state.convergence_score is not None, (
            f"Round {state.round_number} has convergence_score=None"
        )
