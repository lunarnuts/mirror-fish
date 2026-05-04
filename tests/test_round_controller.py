"""Tests for RoundController — round orchestration, task generation, file output."""

from __future__ import annotations

import asyncio
import math
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.models import AgentPersona, Opinion, RoundState, WorkItem
from mirrorfish.providers.base import LLMResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_personas(key_count: int, crowd_count: int) -> dict[str, AgentPersona]:
    """Create test personas: first key_count are key agents, rest are crowd."""
    personas: dict[str, AgentPersona] = {}
    for i in range(key_count):
        agent_id = f"key-{i:03d}"
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=f"Key Agent {i}",
            role="analyst",
            background=f"Key background {i}",
            traits=["analytical"],
            initial_opinion=Opinion(
                position="neutral", confidence=0.5, reasoning="starting position"
            ),
        )
    for i in range(crowd_count):
        agent_id = f"crowd-{i:03d}"
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=f"Crowd Agent {i}",
            role="observer",
            background=f"Crowd background {i}",
            traits=["passive"],
        )
    return personas


def _make_key_response(agent_id: str) -> str:
    """LLM response for a key agent."""
    return (
        f"OPINION: I support the proposal\n"
        f"CONFIDENCE: 0.7\n"
        f"REASONING: Based on evidence from {agent_id}\n"
        f"INFLUENCES: key-000, key-001\n"
        f"SPEECH: I think this is a good direction"
    )


def _make_crowd_response(agent_ids: list[str]) -> str:
    """LLM response for a crowd batch."""
    blocks = []
    for aid in agent_ids:
        blocks.append(
            f"AGENT:{aid}\n"
            f"OPINION: Following the consensus\n"
            f"CONFIDENCE: 0.5\n"
            f"REASONING: Crowd reasoning for {aid}\n"
            f"INFLUENCES: key-000\n"
            f"SPEECH: I agree"
        )
    return "\n\n".join(blocks)


class FakeProvider:
    """Minimal mock provider that returns canned responses."""

    async def generate(self, task):
        work_item = task.work_item
        if work_item.task_type == "key":
            content = _make_key_response(work_item.agent_id)
        else:
            agent_ids = work_item.payload.get("agent_ids", [])
            content = _make_crowd_response(agent_ids)

        return LLMResponse(
            content=content,
            model="mock",
            input_tokens=100,
            output_tokens=50,
            latency_ms=10.0,
        )

    async def count_tokens(self, text: str) -> int:
        return len(text.split())

    def model_name(self) -> str:
        return "mock"

    async def health_check(self) -> bool:
        return True


@pytest.fixture
def tmp_output(tmp_path):
    """Provide a temporary output directory."""
    return str(tmp_path)


@pytest.fixture
def small_config(tmp_output):
    """Config with 3 key agents, 7 crowd, batch_size=3."""
    return SimulationConfig(
        key_agent_count=3,
        crowd_agent_count=7,
        crowd_batch_size=3,
        max_rounds=5,
        max_concurrency=2,
        output_dir=tmp_output,
    )


@pytest.fixture
def personas(small_config):
    """Personas matching small_config counts."""
    return _make_personas(
        key_count=small_config.key_agent_count,
        crowd_count=small_config.crowd_agent_count,
    )


@pytest.fixture
def queue():
    return GlobalQueue()


@pytest.fixture
def context_builder(personas, small_config):
    all_ids = list(personas.keys())
    key_ids = all_ids[: small_config.key_agent_count]
    return ContextBuilder(
        persona_registry=personas,
        world_state="Test topic: Should we adopt renewable energy?",
        key_agent_ids=key_ids,
        all_agent_ids=all_ids,
    )


def _make_controller(
    config: SimulationConfig,
    queue: GlobalQueue,
    personas: dict[str, AgentPersona],
    context_builder: ContextBuilder,
) -> RoundController:
    """Build RoundController with FakeProvider-backed pool."""
    provider = FakeProvider()
    pool = WorkerPool(
        config=config,
        queue=queue,
        provider=provider,
        task_resolver=context_builder.as_task_resolver(),
        result_callback=None,  # Will be replaced below
    )
    controller = RoundController(
        config=config,
        queue=queue,
        pool=pool,
        context_builder=context_builder,
        personas=personas,
    )
    # Wire the controller's result_callback into the pool
    pool._result_callback = controller.result_callback
    return controller


# ---------------------------------------------------------------------------
# Task generation tests
# ---------------------------------------------------------------------------


class TestTaskGeneration:
    """Test _generate_round_tasks produces correct counts and types."""

    def test_key_agent_count(self, small_config, queue, personas, context_builder):
        controller = _make_controller(small_config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)

        key_tasks = [t for t in tasks if t.task_type == "key"]
        assert len(key_tasks) == small_config.key_agent_count

    def test_crowd_batch_count(self, small_config, queue, personas, context_builder):
        controller = _make_controller(small_config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)

        crowd_tasks = [t for t in tasks if t.task_type == "crowd"]
        expected_batches = math.ceil(
            small_config.crowd_agent_count / small_config.crowd_batch_size
        )
        assert len(crowd_tasks) == expected_batches

    def test_total_task_count(self, small_config, queue, personas, context_builder):
        controller = _make_controller(small_config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)

        expected_batches = math.ceil(
            small_config.crowd_agent_count / small_config.crowd_batch_size
        )
        expected_total = small_config.key_agent_count + expected_batches
        assert len(tasks) == expected_total

    def test_key_tasks_have_priority_1(self, small_config, queue, personas, context_builder):
        controller = _make_controller(small_config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)

        for t in tasks:
            if t.task_type == "key":
                assert t.priority == 1

    def test_crowd_tasks_have_priority_0(self, small_config, queue, personas, context_builder):
        controller = _make_controller(small_config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)

        for t in tasks:
            if t.task_type == "crowd":
                assert t.priority == 0

    def test_crowd_batch_payload_contains_agent_ids(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)

        crowd_tasks = [t for t in tasks if t.task_type == "crowd"]
        all_crowd_ids_in_batches = []
        for t in crowd_tasks:
            batch_ids = t.payload["agent_ids"]
            assert len(batch_ids) <= small_config.crowd_batch_size
            all_crowd_ids_in_batches.extend(batch_ids)

        # All crowd agents should appear exactly once across all batches
        all_ids = list(personas.keys())
        crowd_ids = all_ids[small_config.key_agent_count :]
        assert sorted(all_crowd_ids_in_batches) == sorted(crowd_ids)

    def test_no_tasks_when_no_agents(self, tmp_output):
        """Empty personas dict → 0 tasks."""
        config = SimulationConfig(
            key_agent_count=0,
            crowd_agent_count=0,
            crowd_batch_size=5,
            output_dir=tmp_output,
        )
        queue = GlobalQueue()
        personas: dict[str, AgentPersona] = {}
        context_builder = ContextBuilder(
            persona_registry=personas,
            world_state="test",
            key_agent_ids=[],
            all_agent_ids=[],
        )
        controller = _make_controller(config, queue, personas, context_builder)
        tasks = controller._generate_round_tasks(1)
        assert len(tasks) == 0


# ---------------------------------------------------------------------------
# Round synchronization tests
# ---------------------------------------------------------------------------


class TestRoundExecution:
    """Test run_round synchronization and result processing."""

    @pytest.mark.asyncio
    async def test_single_round_completes(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            state = await controller.run_round(1)
        finally:
            await controller._pool.stop()

        assert state.round_number == 1
        assert state.completed_tasks == state.total_tasks
        assert state.total_tasks > 0

    @pytest.mark.asyncio
    async def test_round_produces_opinions(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        # Start pool manually since run_round doesn't manage pool lifecycle
        await controller._pool.start()
        try:
            state = await controller.run_round(1)
        finally:
            await controller._pool.stop()

        # Should have opinions for key agents
        key_ids = list(personas.keys())[: small_config.key_agent_count]
        for kid in key_ids:
            assert kid in state.opinions
            assert state.opinions[kid].confidence == 0.7

    @pytest.mark.asyncio
    async def test_round_produces_crowd_opinions(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            state = await controller.run_round(1)
        finally:
            await controller._pool.stop()

        # Should have opinions for crowd agents
        crowd_ids = list(personas.keys())[small_config.key_agent_count :]
        for cid in crowd_ids:
            assert cid in state.opinions
            assert state.opinions[cid].confidence == 0.5

    @pytest.mark.asyncio
    async def test_round_states_accumulate(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
            await controller.run_round(2)
        finally:
            await controller._pool.stop()

        assert len(controller.round_states) == 2
        assert controller.round_states[0].round_number == 1
        assert controller.round_states[1].round_number == 2


# ---------------------------------------------------------------------------
# Markdown file output tests
# ---------------------------------------------------------------------------


class TestRoundFileOutput:
    """Test _write_round_file produces correct markdown."""

    @pytest.mark.asyncio
    async def test_round_file_created(
        self, small_config, queue, personas, context_builder, tmp_output
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
        finally:
            await controller._pool.stop()

        round_file = Path(tmp_output) / "rounds" / "round-001.md"
        assert round_file.exists()

    @pytest.mark.asyncio
    async def test_round_file_contains_key_agents(
        self, small_config, queue, personas, context_builder, tmp_output
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
        finally:
            await controller._pool.stop()

        round_file = Path(tmp_output) / "rounds" / "round-001.md"
        content = round_file.read_text()

        assert "## Key Agent Responses" in content
        assert "key-000" in content

    @pytest.mark.asyncio
    async def test_round_file_contains_crowd_section(
        self, small_config, queue, personas, context_builder, tmp_output
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
        finally:
            await controller._pool.stop()

        round_file = Path(tmp_output) / "rounds" / "round-001.md"
        content = round_file.read_text()

        assert "## Crowd Agent Summaries" in content
        assert "crowd-000" in content

    @pytest.mark.asyncio
    async def test_multiple_round_files(
        self, small_config, queue, personas, context_builder, tmp_output
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
            await controller.run_round(2)
        finally:
            await controller._pool.stop()

        assert (Path(tmp_output) / "rounds" / "round-001.md").exists()
        assert (Path(tmp_output) / "rounds" / "round-002.md").exists()


# ---------------------------------------------------------------------------
# Simulation loop tests
# ---------------------------------------------------------------------------


class TestRunSimulation:
    """Test run_simulation manages pool lifecycle and round iteration."""

    @pytest.mark.asyncio
    async def test_run_simulation_executes_n_rounds(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        states = await controller.run_simulation(max_rounds=3)

        assert len(states) == 3
        assert all(s.round_number == i + 1 for i, s in enumerate(states))

    @pytest.mark.asyncio
    async def test_run_simulation_creates_output_files(
        self, small_config, queue, personas, context_builder, tmp_output
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller.run_simulation(max_rounds=2)

        rounds_dir = Path(tmp_output) / "rounds"
        assert rounds_dir.exists()
        files = sorted(rounds_dir.glob("round-*.md"))
        assert len(files) == 2

    @pytest.mark.asyncio
    async def test_run_simulation_uses_config_max_rounds(
        self, queue, personas, context_builder, tmp_output
    ):
        config = SimulationConfig(
            key_agent_count=3,
            crowd_agent_count=7,
            crowd_batch_size=3,
            max_rounds=2,
            max_concurrency=2,
            output_dir=tmp_output,
        )
        controller = _make_controller(config, queue, personas, context_builder)
        states = await controller.run_simulation()

        assert len(states) == 2

    @pytest.mark.asyncio
    async def test_round_state_populated_correctly(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        states = await controller.run_simulation(max_rounds=1)

        state = states[0]
        assert isinstance(state, RoundState)
        assert state.round_number == 1
        assert state.completed_tasks > 0
        assert state.total_tasks == state.completed_tasks
        # Should have opinions for all agents
        total_agents = small_config.key_agent_count + small_config.crowd_agent_count
        assert len(state.opinions) == total_agents


# ---------------------------------------------------------------------------
# Influences extraction tests
# ---------------------------------------------------------------------------


class TestLastInfluences:
    """Test last_influences property exposes per-agent influence lists."""

    @pytest.mark.asyncio
    async def test_last_influences_populated_after_round(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
        finally:
            await controller._pool.stop()

        influences = controller.last_influences
        # Key agents report "key-000, key-001" in their INFLUENCES section
        assert isinstance(influences, dict)
        # At least key agents should have non-empty influences
        key_ids = list(personas.keys())[: small_config.key_agent_count]
        for kid in key_ids:
            assert kid in influences
            assert isinstance(influences[kid], list)
            assert len(influences[kid]) > 0

    @pytest.mark.asyncio
    async def test_last_influences_empty_before_any_round(
        self, small_config, queue, personas, context_builder
    ):
        controller = _make_controller(small_config, queue, personas, context_builder)
        assert controller.last_influences == {}

    @pytest.mark.asyncio
    async def test_last_influences_returns_copy(
        self, small_config, queue, personas, context_builder
    ):
        """Mutating returned dict should not affect controller state."""
        controller = _make_controller(small_config, queue, personas, context_builder)
        await controller._pool.start()
        try:
            await controller.run_round(1)
        finally:
            await controller._pool.stop()

        influences = controller.last_influences
        influences["mutated"] = ["x"]
        # Original should be unaffected
        assert "mutated" not in controller.last_influences
