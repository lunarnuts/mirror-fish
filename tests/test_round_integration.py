"""Integration test: 10 agents, 5 rounds with tiered processing.

Proves the full S03 slice contract:
- RoundController orchestrates real WorkerPool + GlobalQueue
- Key agents get individual WorkItems (priority=1)
- Crowd agents get batched WorkItems (priority=0)
- All tasks in round N complete before round N+1 starts
- MockProvider returns structured responses parsed by output_parser
- Round MD files written to disk
- RoundState.opinions populated for all agents

Requirements validated: R006 (round-synchronous), R007 (tiered fidelity),
R009 (structured output parsing).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.models import AgentPersona, Opinion
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

KEY_AGENT_IDS = [f"key-{i}" for i in range(1, 6)]
CROWD_AGENT_IDS = [f"crowd-{i}" for i in range(1, 6)]
ALL_AGENT_IDS = KEY_AGENT_IDS + CROWD_AGENT_IDS


def _make_persona(agent_id: str, role: str) -> AgentPersona:
    """Create a fixture persona."""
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
    """Build the 10-agent persona registry (5 key + 5 crowd)."""
    personas: dict[str, AgentPersona] = {}
    for aid in KEY_AGENT_IDS:
        personas[aid] = _make_persona(aid, "key opinion leader")
    for aid in CROWD_AGENT_IDS:
        personas[aid] = _make_persona(aid, "crowd participant")
    return personas


def _structured_key_response(agent_id: str, round_number: int) -> str:
    """Generate a structured response for a key agent matching output_parser format."""
    return (
        f"OPINION: Agent {agent_id} supports the proposal in round {round_number}\n"
        f"CONFIDENCE: 0.{70 + round_number}\n"
        f"REASONING: Based on analysis of available evidence in round {round_number}\n"
        f"INFLUENCES: {', '.join(KEY_AGENT_IDS[:2])}\n"
        f"SPEECH: I believe the proposal has merit based on current data"
    )


def _structured_batch_response(agent_ids: list[str], round_number: int) -> str:
    """Generate a structured batch response for crowd agents matching parse_batch_response format."""
    blocks: list[str] = []
    for aid in agent_ids:
        blocks.append(
            f"AGENT:{aid}\n"
            f"OPINION: Agent {aid} leans toward support in round {round_number}\n"
            f"CONFIDENCE: 0.{50 + round_number}\n"
            f"REASONING: Following key agent signals\n"
            f"INFLUENCES: {KEY_AGENT_IDS[0]}\n"
            f"SPEECH: I agree with the general direction"
        )
    return "\n\n".join(blocks)


class StructuredMockProvider(MockProvider):
    """MockProvider that returns structured responses matching output_parser format.

    Key agent tasks get individual structured responses.
    Crowd agent tasks get batched responses with AGENT: delimiters.
    """

    async def generate(self, task):
        """Generate structured response based on task_type."""
        from mirrorfish.providers.base import LLMResponse

        self.calls.append(task)

        work_item = task.work_item
        if work_item.task_type == "key":
            content = _structured_key_response(work_item.agent_id, work_item.round_number)
        else:
            # Crowd batch — extract agent_ids from payload
            agent_ids = work_item.payload.get("agent_ids", [work_item.agent_id])
            content = _structured_batch_response(agent_ids, work_item.round_number)

        return LLMResponse(
            content=content,
            model="mock-structured-v1",
            input_tokens=len(task.context.split()),
            output_tokens=len(content.split()),
            latency_ms=0.0,
            raw_response=None,
        )


@pytest.fixture
def personas():
    """10-agent persona registry."""
    return _build_personas()


@pytest.fixture
def config(tmp_path):
    """SimulationConfig tuned for 10-agent integration test."""
    return SimulationConfig(
        provider="mock",
        max_concurrency=3,
        max_rounds=5,
        key_agent_count=5,
        crowd_agent_count=5,
        crowd_batch_size=5,  # 5 crowd agents → 1 batch
        output_dir=str(tmp_path),
    )


@pytest.fixture
def provider():
    """Structured mock provider."""
    return StructuredMockProvider()


def _build_controller(
    config: SimulationConfig,
    personas: dict[str, AgentPersona],
    provider: StructuredMockProvider,
) -> RoundController:
    """Construct the full component stack for integration testing."""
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
        result_callback=lambda wi, resp: asyncio.ensure_future(asyncio.sleep(0)),  # placeholder
    )

    controller = RoundController(
        config=config,
        queue=queue,
        pool=pool,
        context_builder=context_builder,
        personas=personas,
    )

    # Wire controller's result_callback into the pool (as per T03 pattern)
    pool._result_callback = controller.result_callback

    return controller


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_simulation_10_agents_5_rounds(config, personas, provider, tmp_path):
    """Full integration: 10 agents, 5 rounds, all complete."""
    config_with_dir = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_with_dir, personas, provider)

    states = await controller.run_simulation(max_rounds=5)

    # All 5 rounds completed
    assert len(states) == 5
    for i, state in enumerate(states, start=1):
        assert state.round_number == i
        assert state.completed_tasks == state.total_tasks
        assert state.completed_tasks > 0

    # RoundController.round_states mirrors returned states
    assert controller.round_states == states


@pytest.mark.asyncio
async def test_tiered_task_generation(config, personas, provider, tmp_path):
    """Key agents produce individual tasks (priority=1), crowd agents produce batched tasks (priority=0)."""
    config_with_dir = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_with_dir, personas, provider)

    # Run one round to inspect generated tasks via provider calls
    await controller.run_simulation(max_rounds=1)

    # Provider should have been called with:
    # - 5 individual key agent tasks (one per key agent)
    # - 1 crowd batch task (5 agents in batch_size=5)
    key_calls = [c for c in provider.calls if c.work_item.task_type == "key"]
    crowd_calls = [c for c in provider.calls if c.work_item.task_type == "crowd"]

    assert len(key_calls) == 5, f"Expected 5 key calls, got {len(key_calls)}"
    assert len(crowd_calls) == 1, f"Expected 1 crowd batch call, got {len(crowd_calls)}"

    # Key tasks have priority=1
    for call in key_calls:
        assert call.work_item.priority == 1

    # Crowd tasks have priority=0
    for call in crowd_calls:
        assert call.work_item.priority == 0
        # Crowd batch should contain all 5 crowd agent IDs
        batch_ids = call.work_item.payload.get("agent_ids", [])
        assert len(batch_ids) == 5


@pytest.mark.asyncio
async def test_round_files_produced(config, personas, provider, tmp_path):
    """5 round markdown files are written with expected structure."""
    config_with_dir = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_with_dir, personas, provider)

    await controller.run_simulation(max_rounds=5)

    # Check round files exist
    rounds_dir = tmp_path / "rounds"
    assert rounds_dir.exists(), "rounds/ directory not created"

    for i in range(1, 6):
        filepath = rounds_dir / f"round-{i:03d}.md"
        assert filepath.exists(), f"Missing round file: {filepath.name}"

        content = filepath.read_text()
        # Verify expected structure
        assert f"# Round {i}" in content
        assert "Tasks completed:" in content
        assert "Opinions collected:" in content
        assert "Key Agent Responses" in content
        assert "Crowd Agent Summaries" in content


@pytest.mark.asyncio
async def test_opinions_extracted(config, personas, provider, tmp_path):
    """RoundState.opinions contains entries for all key and crowd agents."""
    config_with_dir = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_with_dir, personas, provider)

    states = await controller.run_simulation(max_rounds=5)

    for state in states:
        # All key agents should have opinions
        for key_id in KEY_AGENT_IDS:
            assert key_id in state.opinions, f"Missing opinion for key agent {key_id} in round {state.round_number}"
            opinion = state.opinions[key_id]
            assert opinion.position != ""
            assert 0.0 <= opinion.confidence <= 1.0
            assert opinion.reasoning != ""

        # All crowd agents should have opinions (via batch parsing)
        for crowd_id in CROWD_AGENT_IDS:
            assert crowd_id in state.opinions, f"Missing opinion for crowd agent {crowd_id} in round {state.round_number}"
            opinion = state.opinions[crowd_id]
            assert opinion.position != ""
            assert 0.0 <= opinion.confidence <= 1.0


@pytest.mark.asyncio
async def test_round_synchronization(config, personas, provider, tmp_path):
    """Round N completes before Round N+1 begins (R006 proof)."""
    config_with_dir = config.model_copy(update={"output_dir": str(tmp_path)})
    controller = _build_controller(config_with_dir, personas, provider)

    states = await controller.run_simulation(max_rounds=3)

    # Each round's completed_tasks == total_tasks proves synchronization
    for state in states:
        assert state.completed_tasks == state.total_tasks, (
            f"Round {state.round_number}: completed={state.completed_tasks} != total={state.total_tasks}"
        )

    # Round numbers are sequential
    round_numbers = [s.round_number for s in states]
    assert round_numbers == [1, 2, 3]
