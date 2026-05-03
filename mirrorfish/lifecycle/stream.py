"""JSONL event streaming for simulation lifecycle.

CLIStreamer writes timestamped JSONL events to {output_dir}/.events.jsonl
and provides an async tail reader for real-time CLI progress display.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator


# Terminal event types that signal the reader to stop following
_TERMINAL_EVENTS = frozenset({"simulation_complete", "shutdown"})

EVENTS_FILE = ".events.jsonl"


class CLIStreamer:
    """Append-only JSONL event writer with async file-tail reader.

    Writer side: emit() appends one JSON line per event with UTC ISO timestamp.
    Reader side: tail() asynchronously yields new events as they're written.
    Utility: read_last_n() returns the last N events for status display.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self._events_path = self.output_dir / EVENTS_FILE

    # ------------------------------------------------------------------
    # Writer
    # ------------------------------------------------------------------

    def emit(self, event_type: str, **data: Any) -> dict:
        """Append a timestamped JSONL event to the events file.

        Returns the event dict that was written (useful for testing).
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        event: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            **data,
        }

        line = json.dumps(event, default=str) + "\n"
        with open(self._events_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

        return event

    # ------------------------------------------------------------------
    # Async Reader (tail)
    # ------------------------------------------------------------------

    async def tail(self, follow: bool = True) -> AsyncIterator[dict]:
        """Asynchronously yield JSONL events from the events file.

        If follow=True (default): starts from the current end-of-file and
        yields new events as they appear. Stops on 'simulation_complete'
        or 'shutdown' event.

        If follow=False: reads from the beginning and yields all existing
        events, then stops.
        """
        # Wait for file to exist (if follow mode)
        if follow:
            while not self._events_path.exists():
                await asyncio.sleep(0.1)

        if not self._events_path.exists():
            return

        with open(self._events_path, "r", encoding="utf-8") as f:
            if follow:
                # Seek to end — only yield new events
                f.seek(0, 2)

            while True:
                line = f.readline()
                if line:
                    line = line.strip()
                    if line:
                        try:
                            event = json.loads(line)
                            yield event
                            if follow and event.get("type") in _TERMINAL_EVENTS:
                                return
                        except json.JSONDecodeError:
                            # Skip malformed lines
                            continue
                elif follow:
                    await asyncio.sleep(0.1)
                else:
                    # Not following — done reading existing content
                    return

    # ------------------------------------------------------------------
    # Utility — read last N events
    # ------------------------------------------------------------------

    @staticmethod
    def read_last_n(output_dir: Path, n: int) -> list[dict]:
        """Read the last N events from the JSONL log.

        Returns an empty list if the file doesn't exist or is empty.
        Useful for `mirrorfish status --tail N`.
        """
        events_path = Path(output_dir) / EVENTS_FILE

        if not events_path.exists():
            return []

        events: list[dict] = []
        with open(events_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        return events[-n:] if n < len(events) else events
