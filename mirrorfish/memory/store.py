"""File-based memory store for agent round data and summaries."""

from __future__ import annotations

import json
import re
from pathlib import Path

from mirrorfish.memory.schemas import RoundMemory

_SAFE_AGENT_ID = re.compile(r"^[a-zA-Z0-9_-]+$")


class MemoryStore:
    """Reads and writes agent memory as JSON files on the local filesystem.

    Directory structure:
        {output_dir}/memory/{agent_id}/round_001.json
        {output_dir}/memory/{agent_id}/round_002.json
        {output_dir}/memory/{agent_id}/summary.json
    """

    def __init__(self, output_dir: str) -> None:
        self._base = Path(output_dir) / "memory"

    def _agent_dir(self, agent_id: str) -> Path:
        if not agent_id or not _SAFE_AGENT_ID.match(agent_id):
            raise ValueError(
                f"Invalid agent_id {agent_id!r}: must contain only "
                "alphanumeric, dash, or underscore characters"
            )
        return self._base / agent_id

    def _round_path(self, agent_id: str, round_number: int) -> Path:
        return self._agent_dir(agent_id) / f"round_{round_number:03d}.json"

    def _summary_path(self, agent_id: str) -> Path:
        return self._agent_dir(agent_id) / "summary.json"

    def write_round(self, memory: RoundMemory) -> Path:
        """Serialize a RoundMemory to JSON on disk.

        Creates directories as needed. Returns the written file path.
        """
        path = self._round_path(memory.agent_id, memory.round_number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(memory.model_dump(), indent=2), encoding="utf-8")
        return path

    def read_round(self, agent_id: str, round_number: int) -> RoundMemory | None:
        """Read a single round's memory. Returns None if the file doesn't exist."""
        path = self._round_path(agent_id, round_number)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return RoundMemory.model_validate(data)

    def read_all_rounds(self, agent_id: str) -> list[RoundMemory]:
        """Read all round files for an agent, sorted by round_number."""
        agent_dir = self._agent_dir(agent_id)
        if not agent_dir.exists():
            return []
        rounds: list[RoundMemory] = []
        for path in sorted(agent_dir.glob("round_*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            rounds.append(RoundMemory.model_validate(data))
        rounds.sort(key=lambda r: r.round_number)
        return rounds

    def write_summary(self, agent_id: str, summary: str) -> Path:
        """Write the compressed summary for an agent. Returns the file path."""
        path = self._summary_path(agent_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"agent_id": agent_id, "summary": summary}, indent=2),
            encoding="utf-8",
        )
        return path

    def read_summary(self, agent_id: str) -> str | None:
        """Read an agent's summary. Returns None if no summary exists."""
        path = self._summary_path(agent_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("summary")
