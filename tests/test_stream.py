"""Tests for CLIStreamer JSONL event writer and async tail reader."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mirrorfish.lifecycle.stream import CLIStreamer, EVENTS_FILE


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Provide a temporary output directory for each test."""
    d = tmp_path / "sim_output"
    d.mkdir()
    return d


@pytest.fixture
def streamer(output_dir: Path) -> CLIStreamer:
    """Create a CLIStreamer bound to the temporary output directory."""
    return CLIStreamer(output_dir)


class TestEmit:
    """Writer-side tests."""

    def test_emit_creates_file(self, streamer: CLIStreamer, output_dir: Path) -> None:
        """First emit call should create .events.jsonl."""
        events_path = output_dir / EVENTS_FILE
        assert not events_path.exists()

        streamer.emit("round_start", round=1)

        assert events_path.exists()

    def test_emit_appends_multiple(self, streamer: CLIStreamer, output_dir: Path) -> None:
        """Multiple emit calls append one line each."""
        streamer.emit("round_start", round=1)
        streamer.emit("round_complete", round=1, duration_s=2.5)
        streamer.emit("round_start", round=2)

        events_path = output_dir / EVENTS_FILE
        lines = events_path.read_text().strip().split("\n")
        assert len(lines) == 3

        parsed = [json.loads(l) for l in lines]
        assert parsed[0]["type"] == "round_start"
        assert parsed[1]["type"] == "round_complete"
        assert parsed[1]["duration_s"] == 2.5
        assert parsed[2]["round"] == 2

    def test_events_have_iso_timestamp(self, streamer: CLIStreamer) -> None:
        """Every event must have a 'ts' field with UTC ISO-8601 format."""
        event = streamer.emit("key_statement", persona="Alice", text="hello")

        ts = event["ts"]
        # Should parse as a valid ISO datetime
        parsed = datetime.fromisoformat(ts)
        # Should be UTC (within last few seconds)
        assert parsed.tzinfo is not None or ts.endswith("+00:00") or ts.endswith("Z")

    def test_unknown_event_types_preserved(self, streamer: CLIStreamer, output_dir: Path) -> None:
        """Unknown/custom event types are written without error."""
        streamer.emit("custom_weird_event", foo="bar", count=42)

        events_path = output_dir / EVENTS_FILE
        line = events_path.read_text().strip()
        event = json.loads(line)
        assert event["type"] == "custom_weird_event"
        assert event["foo"] == "bar"
        assert event["count"] == 42

    def test_emit_creates_output_dir_if_missing(self, tmp_path: Path) -> None:
        """Emit should create output_dir if it doesn't exist yet."""
        nested = tmp_path / "deep" / "nested" / "output"
        streamer = CLIStreamer(nested)
        streamer.emit("round_start", round=1)
        assert (nested / EVENTS_FILE).exists()


class TestTail:
    """Async reader-side tests."""

    def test_tail_yields_new_events(self, streamer: CLIStreamer) -> None:
        """Tail with follow=False reads all existing events."""
        streamer.emit("round_start", round=1)
        streamer.emit("round_complete", round=1)
        streamer.emit("round_start", round=2)

        async def run() -> list[dict]:
            events = []
            async for event in streamer.tail(follow=False):
                events.append(event)
            return events

        events = asyncio.run(run())
        assert len(events) == 3
        assert events[0]["type"] == "round_start"
        assert events[1]["type"] == "round_complete"
        assert events[2]["type"] == "round_start"

    def test_tail_follow_stops_on_terminal_event(self, streamer: CLIStreamer) -> None:
        """Tail in follow mode stops when it reads a terminal event."""

        async def run() -> list[dict]:
            # Pre-create file so tail can seek to end immediately
            streamer.emit("setup_event", msg="before tail starts")

            # Write events in background after tail has started
            async def write_events():
                await asyncio.sleep(0.15)
                streamer.emit("round_start", round=1)
                await asyncio.sleep(0.05)
                streamer.emit("simulation_complete", rounds=1)

            task = asyncio.create_task(write_events())
            events = []
            async for event in streamer.tail(follow=True):
                events.append(event)
            await task
            return events

        events = asyncio.run(run())
        assert len(events) == 2
        assert events[0]["type"] == "round_start"
        assert events[-1]["type"] == "simulation_complete"

    def test_tail_gracefully_handles_missing_file(self, tmp_path: Path) -> None:
        """Tail with follow=False on non-existent file returns empty."""
        streamer = CLIStreamer(tmp_path / "nonexistent")

        async def run() -> list[dict]:
            events = []
            async for event in streamer.tail(follow=False):
                events.append(event)
            return events

        events = asyncio.run(run())
        assert events == []

    def test_tail_gracefully_handles_empty_file(self, streamer: CLIStreamer, output_dir: Path) -> None:
        """Tail with follow=False on empty file returns empty."""
        (output_dir / EVENTS_FILE).touch()

        async def run() -> list[dict]:
            events = []
            async for event in streamer.tail(follow=False):
                events.append(event)
            return events

        events = asyncio.run(run())
        assert events == []


class TestReadLastN:
    """Utility method tests."""

    def test_read_last_n_returns_correct_count(self, streamer: CLIStreamer, output_dir: Path) -> None:
        """read_last_n returns exactly N events when more are available."""
        for i in range(10):
            streamer.emit("round_start", round=i)

        result = CLIStreamer.read_last_n(output_dir, 3)
        assert len(result) == 3
        assert result[0]["round"] == 7
        assert result[1]["round"] == 8
        assert result[2]["round"] == 9

    def test_read_last_n_returns_all_when_fewer(self, streamer: CLIStreamer, output_dir: Path) -> None:
        """read_last_n returns all events when fewer than N exist."""
        streamer.emit("round_start", round=1)
        streamer.emit("round_complete", round=1)

        result = CLIStreamer.read_last_n(output_dir, 100)
        assert len(result) == 2

    def test_read_last_n_empty_for_missing_file(self, tmp_path: Path) -> None:
        """read_last_n returns empty list when file doesn't exist."""
        result = CLIStreamer.read_last_n(tmp_path, 5)
        assert result == []
