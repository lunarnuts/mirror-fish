"""Checkpoint manager for simulation state persistence and resume."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ValidationError

from mirrorfish.config import SimulationConfig
from mirrorfish.models import RoundState


class CheckpointData(BaseModel):
    """Schema for checkpoint files — versioned for future migration."""

    version: int = 1
    simulation_id: str
    last_completed_round: int
    total_rounds: int
    round_states: list[dict]
    config: dict
    started_at: str
    checkpointed_at: str


class CheckpointManager:
    """Manages atomic checkpoint writes and resume loading.

    Checkpoint is stored as .checkpoint.json in the output directory.
    Writes are atomic: serialize to .checkpoint.tmp then os.replace to
    .checkpoint.json — prevents corruption if process is killed mid-write.
    """

    CHECKPOINT_FILE = ".checkpoint.json"
    CHECKPOINT_TMP = ".checkpoint.tmp"

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self._checkpoint_path = self.output_dir / self.CHECKPOINT_FILE
        self._tmp_path = self.output_dir / self.CHECKPOINT_TMP

    def save(
        self,
        round_states: list[RoundState],
        config: SimulationConfig,
        simulation_id: str,
        total_rounds: int | None = None,
    ) -> None:
        """Atomically save checkpoint to disk.

        Writes to a tmp file first, then uses os.replace for atomic swap.
        This ensures no partial/corrupt checkpoint on crash.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        last_completed = round_states[-1].round_number if round_states else 0

        data = CheckpointData(
            version=1,
            simulation_id=simulation_id,
            last_completed_round=last_completed,
            total_rounds=total_rounds or config.max_rounds,
            round_states=[rs.model_dump(mode="json") for rs in round_states],
            config=config.model_dump(mode="json"),
            started_at=round_states[0].model_dump().get("started_at", "")
            if round_states
            else "",
            checkpointed_at=datetime.now(timezone.utc).isoformat(),
        )

        # Write to tmp, then atomic replace
        payload = data.model_dump_json(indent=2)
        self._tmp_path.write_text(payload, encoding="utf-8")
        os.replace(self._tmp_path, self._checkpoint_path)

    def load(self) -> CheckpointData | None:
        """Load and validate checkpoint from disk.

        Returns None if:
        - Checkpoint file doesn't exist (FileNotFoundError)
        - Checkpoint file is corrupt/invalid (ValidationError, JSONDecodeError)

        Never raises — callers can safely use `if checkpoint := manager.load()`.
        """
        try:
            raw = self._checkpoint_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return CheckpointData.model_validate(data)
        except (FileNotFoundError, json.JSONDecodeError, ValidationError):
            return None

    def clear(self) -> None:
        """Remove checkpoint file if it exists."""
        self._checkpoint_path.unlink(missing_ok=True)
        self._tmp_path.unlink(missing_ok=True)

    def exists(self) -> bool:
        """Check whether a valid checkpoint file is present on disk."""
        return self._checkpoint_path.exists()
