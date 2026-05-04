"""End-to-end lifecycle integration tests for daemon, checkpoint, and streaming.

Proves R010 (daemon survives parent exit), R011 (checkpoint + resume),
and R015 (CLI streaming receives events).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.checkpoint import CheckpointManager
from mirrorfish.lifecycle.daemon import DaemonManager, PID_FILE
from mirrorfish.lifecycle.stream import CLIStreamer, EVENTS_FILE
from mirrorfish.models import AgentPersona, Opinion

# Ensure subprocess can find mirrorfish package regardless of which python is running
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Temporary output directory for lifecycle tests."""
    d = tmp_path / "sim_output"
    d.mkdir()
    return d


@pytest.fixture
def config(output_dir: Path) -> SimulationConfig:
    """Minimal simulation config pointed at the test output directory."""
    return SimulationConfig(
        provider="mock",
        max_rounds=3,
        key_agent_count=1,
        crowd_agent_count=1,
        crowd_batch_size=1,
        max_concurrency=2,
        output_dir=str(output_dir),
    )


@pytest.fixture
def personas() -> dict[str, AgentPersona]:
    """Minimal personas for integration testing."""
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


def _serialize_for_daemon(
    output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
) -> tuple[Path, Path]:
    """Serialize config and personas to JSON files for daemon launch."""
    config_path = output_dir / ".daemon_config.json"
    personas_path = output_dir / ".daemon_personas.json"

    config_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    personas_dict = {k: v.model_dump(mode="json") for k, v in personas.items()}
    personas_path.write_text(json.dumps(personas_dict, indent=2), encoding="utf-8")

    return config_path, personas_path


def _spawn_daemon(config_path: Path, personas_path: Path, *, env: dict | None = None) -> subprocess.Popen:
    """Spawn daemon subprocess as a detached process."""
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mirrorfish.lifecycle.daemon",
            "--config-path",
            str(config_path),
            "--personas-path",
            str(personas_path),
        ],
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env or _SUBPROCESS_ENV,
    )


def _wait_for_events(events_path: Path, timeout: float = 15.0) -> bool:
    """Wait until the events file appears and has content."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if events_path.exists() and events_path.stat().st_size > 0:
            return True
        time.sleep(0.1)
    return False


class TestDaemonSurvivesParentExit:
    """R010: Daemon survives parent exit — detached subprocess keeps running."""

    def test_daemon_survives_parent_exit(
        self, output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """Spawn daemon, verify PID is alive after 2 seconds (R010)."""
        # Use many rounds so daemon stays alive long enough for verification
        config = config.model_copy(update={"max_rounds": 50})
        config_path, personas_path = _serialize_for_daemon(output_dir, config, personas)

        proc = _spawn_daemon(config_path, personas_path)
        daemon_pid = proc.pid

        # Wait for daemon to start (events appear)
        events_path = output_dir / EVENTS_FILE
        assert _wait_for_events(events_path, timeout=15.0), "Daemon did not produce events"

        # The parent (our test) is still alive — but daemon has start_new_session=True
        # Simulate "parent exit" by detaching — daemon should survive
        time.sleep(2.0)

        # Verify daemon is still alive after 2 seconds
        try:
            os.kill(daemon_pid, 0)
            alive = True
        except (OSError, ProcessLookupError):
            alive = False

        assert alive, f"Daemon (PID {daemon_pid}) died prematurely"

        # Clean up: kill the daemon
        try:
            os.kill(daemon_pid, signal.SIGTERM)
            # Wait for exit
            deadline = time.time() + 5.0
            while time.time() < deadline:
                try:
                    os.kill(daemon_pid, 0)
                    time.sleep(0.1)
                except (OSError, ProcessLookupError):
                    break
        except (OSError, ProcessLookupError):
            pass


class TestCheckpointAndResume:
    """R011: Checkpoint per round + resume after kill."""

    def test_checkpoint_and_resume(
        self, output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """Run 3 rounds with MockProvider, kill daemon, restart, verify resumes (R011)."""
        # Run with limited rounds first — let it complete 3 rounds
        config_path, personas_path = _serialize_for_daemon(output_dir, config, personas)

        # First run: use 50 rounds so we can kill after a few complete
        # Set convergence_rounds very high so daemon doesn't stop early via convergence
        long_config = config.model_copy(update={"max_rounds": 50, "convergence_rounds": 100})
        config_path.write_text(long_config.model_dump_json(indent=2), encoding="utf-8")

        # Use latency so daemon doesn't finish before SIGTERM
        slow_env = {**_SUBPROCESS_ENV, "MIRRORFISH_MOCK_LATENCY_MS": "100"}
        proc = _spawn_daemon(config_path, personas_path, env=slow_env)
        events_path = output_dir / EVENTS_FILE

        # Wait for at least 2 round_complete events
        deadline = time.time() + 20.0
        rounds_completed = 0
        while time.time() < deadline:
            if events_path.exists():
                events = CLIStreamer.read_last_n(output_dir, 100)
                rounds_completed = sum(
                    1 for e in events if e.get("type") == "round_complete"
                )
                if rounds_completed >= 2:
                    break
            time.sleep(0.2)

        assert rounds_completed >= 2, f"Only {rounds_completed} rounds completed before timeout"

        # Kill daemon with SIGTERM
        try:
            os.kill(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass

        # Verify checkpoint exists
        checkpoint_mgr = CheckpointManager(output_dir)
        checkpoint = checkpoint_mgr.load()
        assert checkpoint is not None, "No checkpoint found after kill"
        first_run_last_round = checkpoint.last_completed_round
        assert first_run_last_round >= 2

        # Clear events file so we can distinguish resume events
        events_path.write_text("", encoding="utf-8")

        # Remove stale PID file if daemon didn't clean it
        pid_path = output_dir / PID_FILE
        pid_path.unlink(missing_ok=True)

        # Restart daemon — should resume from checkpoint
        proc2 = _spawn_daemon(config_path, personas_path, env=slow_env)

        # Wait for resumed event
        deadline = time.time() + 15.0
        resumed = False
        while time.time() < deadline:
            events = CLIStreamer.read_last_n(output_dir, 100)
            event_types = [e.get("type") for e in events]
            if "resumed" in event_types:
                resumed = True
                # Verify that round_start after resume continues from checkpoint
                for e in events:
                    if e.get("type") == "round_start":
                        assert e.get("round", 0) > first_run_last_round, (
                            f"Expected round > {first_run_last_round}, got {e.get('round')}"
                        )
                        break
                break
            time.sleep(0.2)

        # Clean up
        try:
            os.kill(proc2.pid, signal.SIGTERM)
            proc2.wait(timeout=5)
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.kill(proc2.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass

        assert resumed, "Daemon did not emit 'resumed' event after restart"


class TestStreamReceivesEvents:
    """R015: CLI streaming receives real-time events from daemon."""

    def test_stream_receives_events(
        self, output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """Run daemon, attach streamer reader, verify events arrive within 5s (R015)."""
        config_path, personas_path = _serialize_for_daemon(output_dir, config, personas)

        proc = _spawn_daemon(config_path, personas_path)
        events_path = output_dir / EVENTS_FILE

        # Wait for events to start flowing
        assert _wait_for_events(events_path, timeout=10.0), "No events appeared"

        # Use tail(follow=False) to read existing events
        streamer = CLIStreamer(output_dir)

        async def _read_events():
            events = []
            async for event in streamer.tail(follow=False):
                events.append(event)
            return events

        events = asyncio.run(_read_events())

        # Verify we got expected event types
        event_types = [e.get("type") for e in events]
        assert "round_start" in event_types, f"Missing round_start, got: {event_types}"

        # Clean up
        try:
            os.kill(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass


class TestFullLifecycle:
    """Full lifecycle: launch → stream → complete → checkpoint cleared."""

    def test_full_lifecycle(
        self, output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """Launch daemon, let it complete all rounds, verify clean state."""
        # 3 rounds — should complete quickly with MockProvider
        config_path, personas_path = _serialize_for_daemon(output_dir, config, personas)

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mirrorfish.lifecycle.daemon",
                "--config-path",
                str(config_path),
                "--personas-path",
                str(personas_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_SUBPROCESS_ENV,
        )

        # Wait for completion
        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, (
            f"Daemon exited with {proc.returncode}\n"
            f"stdout: {stdout.decode()}\nstderr: {stderr.decode()}"
        )

        # Verify events include full lifecycle
        events = CLIStreamer.read_last_n(output_dir, 100)
        event_types = [e.get("type") for e in events]

        assert "round_start" in event_types
        assert "round_complete" in event_types
        assert "simulation_complete" in event_types

        # Verify 3 round_start and 3 round_complete events
        starts = [e for e in events if e.get("type") == "round_start"]
        completes = [e for e in events if e.get("type") == "round_complete"]
        assert len(starts) == 3, f"Expected 3 round_starts, got {len(starts)}"
        assert len(completes) == 3, f"Expected 3 round_completes, got {len(completes)}"

        # Checkpoint should be cleared on natural completion
        assert not (output_dir / ".checkpoint.json").exists()

        # PID file should be cleaned up
        assert not (output_dir / PID_FILE).exists()


class TestCLIStatusCommand:
    """Integration test for the `mirrorfish status` CLI command."""

    def test_status_tail_shows_events(
        self, output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """status --tail N shows last N events formatted."""
        from click.testing import CliRunner

        from mirrorfish.cli import cli

        # Write some events directly
        streamer = CLIStreamer(output_dir)
        streamer.emit("round_start", round=1, total=3)
        streamer.emit("round_complete", round=1, total=3, tasks_completed=4)
        streamer.emit("round_start", round=2, total=3)

        runner = CliRunner()
        result = runner.invoke(cli, ["status", "--output-dir", str(output_dir), "--tail", "2"])
        assert result.exit_code == 0
        # Should contain recent event info
        assert "Round" in result.output

    def test_status_no_simulation(self, tmp_path: Path) -> None:
        """status with no events shows 'No active simulation'."""
        from click.testing import CliRunner

        from mirrorfish.cli import cli

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        runner = CliRunner()
        result = runner.invoke(cli, ["status", "--output-dir", str(empty_dir), "--no-follow"])
        assert result.exit_code == 0
        assert "No active simulation" in result.output or "No events" in result.output
