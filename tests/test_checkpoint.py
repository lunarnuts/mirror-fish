"""Tests for CheckpointManager — atomic writes, load, and resume."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.checkpoint import CheckpointData, CheckpointManager
from mirrorfish.models import Opinion, RoundState


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Provide a temporary output directory for checkpoint tests."""
    d = tmp_path / "sim_output"
    d.mkdir()
    return d


@pytest.fixture
def manager(output_dir: Path) -> CheckpointManager:
    """Provide a CheckpointManager with a temp output directory."""
    return CheckpointManager(output_dir)


@pytest.fixture
def sample_config() -> SimulationConfig:
    """Minimal simulation config for testing."""
    return SimulationConfig(max_rounds=10)


@pytest.fixture
def sample_round_states() -> list[RoundState]:
    """Two sample round states with opinions."""
    return [
        RoundState(
            round_number=1,
            completed_tasks=5,
            total_tasks=5,
            opinions={
                "agent_1": Opinion(
                    position="agree", confidence=0.8, reasoning="Because X"
                ),
                "agent_2": Opinion(
                    position="disagree", confidence=0.6, reasoning="Because Y"
                ),
            },
            convergence_score=0.3,
        ),
        RoundState(
            round_number=2,
            completed_tasks=5,
            total_tasks=5,
            opinions={
                "agent_1": Opinion(
                    position="agree", confidence=0.9, reasoning="Still X"
                ),
                "agent_2": Opinion(
                    position="neutral", confidence=0.5, reasoning="Reconsidering"
                ),
            },
            convergence_score=0.5,
        ),
    ]


class TestCheckpointManagerSave:
    """Tests for the save operation."""

    def test_save_creates_file(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
        output_dir: Path,
    ) -> None:
        """save() creates .checkpoint.json in output directory."""
        manager.save(sample_round_states, sample_config, "sim-001")

        checkpoint_path = output_dir / ".checkpoint.json"
        assert checkpoint_path.exists()

        data = json.loads(checkpoint_path.read_text())
        assert data["version"] == 1
        assert data["simulation_id"] == "sim-001"
        assert data["last_completed_round"] == 2
        assert data["total_rounds"] == 10
        assert len(data["round_states"]) == 2

    def test_save_serializes_opinions_correctly(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
        output_dir: Path,
    ) -> None:
        """Opinions dict[str, Opinion] round-trips through JSON correctly."""
        manager.save(sample_round_states, sample_config, "sim-002")

        checkpoint_path = output_dir / ".checkpoint.json"
        data = json.loads(checkpoint_path.read_text())
        opinions = data["round_states"][0]["opinions"]

        assert "agent_1" in opinions
        assert opinions["agent_1"]["position"] == "agree"
        assert opinions["agent_1"]["confidence"] == 0.8
        assert opinions["agent_1"]["reasoning"] == "Because X"

    def test_save_includes_checkpointed_at_timestamp(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
        output_dir: Path,
    ) -> None:
        """Checkpoint includes a checkpointed_at ISO timestamp."""
        manager.save(sample_round_states, sample_config, "sim-003")

        checkpoint_path = output_dir / ".checkpoint.json"
        data = json.loads(checkpoint_path.read_text())
        assert "checkpointed_at" in data
        assert len(data["checkpointed_at"]) > 0

    def test_atomic_write_uses_replace(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
    ) -> None:
        """save() uses os.replace for atomic file swap."""
        with patch("mirrorfish.lifecycle.checkpoint.os.replace") as mock_replace:
            manager.save(sample_round_states, sample_config, "sim-004")

            mock_replace.assert_called_once()
            args = mock_replace.call_args[0]
            assert str(args[0]).endswith(".checkpoint.tmp")
            assert str(args[1]).endswith(".checkpoint.json")


class TestCheckpointManagerLoad:
    """Tests for the load operation."""

    def test_load_returns_data(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
    ) -> None:
        """load() returns validated CheckpointData after save."""
        manager.save(sample_round_states, sample_config, "sim-005")

        result = manager.load()
        assert result is not None
        assert isinstance(result, CheckpointData)
        assert result.simulation_id == "sim-005"
        assert result.last_completed_round == 2
        assert result.version == 1
        assert len(result.round_states) == 2

    def test_load_missing_returns_none(
        self, manager: CheckpointManager
    ) -> None:
        """load() returns None when checkpoint file doesn't exist."""
        result = manager.load()
        assert result is None

    def test_load_corrupt_returns_none(
        self, manager: CheckpointManager, output_dir: Path
    ) -> None:
        """load() returns None when checkpoint file contains invalid JSON."""
        checkpoint_path = output_dir / ".checkpoint.json"
        checkpoint_path.write_text("not valid json {{{", encoding="utf-8")

        result = manager.load()
        assert result is None

    def test_load_invalid_schema_returns_none(
        self, manager: CheckpointManager, output_dir: Path
    ) -> None:
        """load() returns None when JSON is valid but schema is wrong."""
        checkpoint_path = output_dir / ".checkpoint.json"
        checkpoint_path.write_text(
            json.dumps({"some": "random", "data": True}), encoding="utf-8"
        )

        result = manager.load()
        assert result is None


class TestCheckpointManagerClear:
    """Tests for clear and exists operations."""

    def test_clear_removes_file(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
        output_dir: Path,
    ) -> None:
        """clear() removes the checkpoint file."""
        manager.save(sample_round_states, sample_config, "sim-006")
        assert manager.exists()

        manager.clear()
        assert not manager.exists()
        assert not (output_dir / ".checkpoint.json").exists()

    def test_clear_noop_when_no_checkpoint(
        self, manager: CheckpointManager
    ) -> None:
        """clear() doesn't raise when no checkpoint exists."""
        manager.clear()  # Should not raise

    def test_exists_false_initially(
        self, manager: CheckpointManager
    ) -> None:
        """exists() returns False before any save."""
        assert not manager.exists()

    def test_exists_true_after_save(
        self,
        manager: CheckpointManager,
        sample_round_states: list[RoundState],
        sample_config: SimulationConfig,
    ) -> None:
        """exists() returns True after save."""
        manager.save(sample_round_states, sample_config, "sim-007")
        assert manager.exists()
