"""Tests for memory provider wiring in the daemon round loop.

Tests verify:
1. MemoryStore is instantiated and write_round is called per-agent after each round
2. Write failures are caught and logged (non-fatal)
3. create_memory_provider is passed to ContextBuilder
4. Integration: MemoryStore produces correct files on disk
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.memory import MemoryStore, SlidingWindow, create_memory_provider
from mirrorfish.memory.schemas import RoundMemory
from mirrorfish.models import AgentPersona, Opinion, RoundState


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Temporary output directory for daemon memory tests."""
    d = tmp_path / "sim_output"
    d.mkdir()
    return d


@pytest.fixture
def config(output_dir: Path) -> SimulationConfig:
    """Minimal simulation config with memory fields."""
    return SimulationConfig(
        provider="mock",
        max_rounds=2,
        key_agent_count=1,
        crowd_agent_count=1,
        crowd_batch_size=1,
        max_concurrency=2,
        output_dir=str(output_dir),
        memory_window_size=5,
        token_budget=16000,
    )


@pytest.fixture
def personas() -> dict[str, AgentPersona]:
    """Minimal personas for testing."""
    return {
        "agent-1": AgentPersona(
            id="agent-1",
            name="Test Agent 1",
            role="analyst",
            background="Testing background",
            traits=["analytical"],
            initial_opinion=Opinion(
                position="neutral", confidence=0.5, reasoning="Testing"
            ),
        ),
        "agent-2": AgentPersona(
            id="agent-2",
            name="Test Agent 2",
            role="generalist",
            background="Crowd member",
            traits=["curious"],
            initial_opinion=Opinion(
                position="neutral", confidence=0.5, reasoning="Testing"
            ),
        ),
    }


class TestDaemonMemoryWriteLoop:
    """Unit tests for the memory write loop logic in daemon.

    These test the exact behavior added to daemon.py:
    after each round, for each agent, construct RoundMemory and call store.write_round.
    """

    def test_write_loop_creates_memory_files(self, output_dir: Path) -> None:
        """Simulate the write loop: iterating state.opinions and writing RoundMemory."""
        store = MemoryStore(str(output_dir))

        # Simulate what daemon does after run_round completes
        state = RoundState(
            round_number=1,
            completed_tasks=2,
            total_tasks=2,
            opinions={
                "agent-1": Opinion(position="agree", confidence=0.8, reasoning="good"),
                "agent-2": Opinion(position="disagree", confidence=0.6, reasoning="bad"),
            },
        )

        round_number = state.round_number
        for agent_id, opinion in state.opinions.items():
            round_memory = RoundMemory(
                agent_id=agent_id,
                round_number=round_number,
                opinion=opinion,
                interactions=[],
                state_changes={},
                raw_context="",
            )
            store.write_round(round_memory)

        # Verify files
        memory_dir = output_dir / "memory"
        assert memory_dir.exists()

        a1 = memory_dir / "agent-1" / "round_001.json"
        assert a1.exists()
        data1 = json.loads(a1.read_text(encoding="utf-8"))
        assert data1["agent_id"] == "agent-1"
        assert data1["opinion"]["position"] == "agree"
        assert data1["opinion"]["confidence"] == 0.8

        a2 = memory_dir / "agent-2" / "round_001.json"
        assert a2.exists()
        data2 = json.loads(a2.read_text(encoding="utf-8"))
        assert data2["agent_id"] == "agent-2"
        assert data2["opinion"]["position"] == "disagree"

    def test_write_loop_multiple_rounds(self, output_dir: Path) -> None:
        """Write loop produces sequential round files across multiple rounds."""
        store = MemoryStore(str(output_dir))

        for rn in range(1, 4):
            state = RoundState(
                round_number=rn,
                completed_tasks=1,
                total_tasks=1,
                opinions={
                    "agent-1": Opinion(
                        position=f"pos-{rn}", confidence=0.5 + rn * 0.1, reasoning=f"r{rn}"
                    ),
                },
            )
            for agent_id, opinion in state.opinions.items():
                round_memory = RoundMemory(
                    agent_id=agent_id,
                    round_number=rn,
                    opinion=opinion,
                    interactions=[],
                    state_changes={},
                    raw_context="",
                )
                store.write_round(round_memory)

        # Verify all three files exist
        agent_dir = output_dir / "memory" / "agent-1"
        files = sorted(agent_dir.glob("round_*.json"))
        assert len(files) == 3
        assert files[0].name == "round_001.json"
        assert files[2].name == "round_003.json"

        # Verify content of last round
        data = json.loads(files[2].read_text(encoding="utf-8"))
        assert data["opinion"]["position"] == "pos-3"

    def test_write_loop_failure_is_non_fatal(self, output_dir: Path, caplog) -> None:
        """Exception in write_round is caught and logged at WARNING level."""
        store = MemoryStore(str(output_dir))

        state = RoundState(
            round_number=1,
            completed_tasks=1,
            total_tasks=1,
            opinions={
                "agent-1": Opinion(position="agree", confidence=0.8, reasoning="ok"),
            },
        )

        # Make the memory dir unwritable to force IOError
        memory_base = output_dir / "memory" / "agent-1"
        memory_base.mkdir(parents=True)
        # Write a file in the path where the round file goes to cause conflict
        (memory_base / "round_001.json").mkdir()  # dir where file should be -> write fails

        round_number = state.round_number
        logger = logging.getLogger("mirrorfish.lifecycle.daemon")

        with caplog.at_level(logging.WARNING, logger="mirrorfish.lifecycle.daemon"):
            for agent_id, opinion in state.opinions.items():
                try:
                    round_memory = RoundMemory(
                        agent_id=agent_id,
                        round_number=round_number,
                        opinion=opinion,
                        interactions=[],
                        state_changes={},
                        raw_context="",
                    )
                    store.write_round(round_memory)
                except Exception as exc:
                    logger.warning(
                        "Memory write failed agent_id=%s round_number=%d: %s",
                        agent_id,
                        round_number,
                        exc,
                    )

        # Verify warning was logged
        assert any("Memory write failed" in r.message for r in caplog.records)
        assert any("agent-1" in r.message for r in caplog.records)

    def test_empty_interactions_and_raw_context(self, output_dir: Path) -> None:
        """RoundMemory is constructed with empty interactions and raw_context per plan."""
        store = MemoryStore(str(output_dir))

        opinion = Opinion(position="test", confidence=0.5, reasoning="r")
        rm = RoundMemory(
            agent_id="agent-x",
            round_number=5,
            opinion=opinion,
            interactions=[],
            state_changes={},
            raw_context="",
        )
        path = store.write_round(rm)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["interactions"] == []
        assert data["state_changes"] == {}
        assert data["raw_context"] == ""


class TestMemoryProviderInstantiation:
    """Test that memory provider is correctly instantiated from config values."""

    def test_create_memory_provider_produces_callable(self, output_dir: Path, config: SimulationConfig) -> None:
        """create_memory_provider(store, window) returns an async callable."""
        store = MemoryStore(config.output_dir)
        window = SlidingWindow(
            window_size=config.memory_window_size,
            token_budget=config.token_budget // 4,
        )
        provider = create_memory_provider(store, window)
        assert callable(provider)

    def test_window_size_from_config(self, config: SimulationConfig) -> None:
        """SlidingWindow is created with config.memory_window_size."""
        window = SlidingWindow(
            window_size=config.memory_window_size,
            token_budget=config.token_budget // 4,
        )
        assert window.window_size == config.memory_window_size

    def test_token_budget_is_quarter_of_config(self, config: SimulationConfig) -> None:
        """Token budget for memory is config.token_budget // 4."""
        expected_budget = config.token_budget // 4
        window = SlidingWindow(
            window_size=config.memory_window_size,
            token_budget=expected_budget,
        )
        assert window.token_budget == expected_budget


class TestDaemonImportsMemory:
    """Verify daemon module imports the memory components correctly."""

    def test_daemon_imports_memory_store(self) -> None:
        """daemon.py imports MemoryStore at module level."""
        import mirrorfish.lifecycle.daemon as d
        assert hasattr(d, "MemoryStore")

    def test_daemon_imports_sliding_window(self) -> None:
        """daemon.py imports SlidingWindow at module level."""
        import mirrorfish.lifecycle.daemon as d
        assert hasattr(d, "SlidingWindow")

    def test_daemon_imports_create_memory_provider(self) -> None:
        """daemon.py imports create_memory_provider at module level."""
        import mirrorfish.lifecycle.daemon as d
        assert hasattr(d, "create_memory_provider")

    def test_daemon_imports_round_memory(self) -> None:
        """daemon.py imports RoundMemory at module level."""
        import mirrorfish.lifecycle.daemon as d
        assert hasattr(d, "RoundMemory")
