"""Tests for DaemonManager and daemon subprocess lifecycle."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.daemon import DaemonManager, PID_FILE
from mirrorfish.lifecycle.stream import CLIStreamer
from mirrorfish.models import AgentPersona, Opinion

# Ensure subprocess can find mirrorfish package regardless of which python is running
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_SUBPROCESS_ENV = {**os.environ, "PYTHONPATH": PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Temporary output directory for daemon tests."""
    d = tmp_path / "sim_output"
    d.mkdir()
    return d


@pytest.fixture
def config() -> SimulationConfig:
    """Minimal simulation config for testing."""
    return SimulationConfig(
        provider="mock",
        max_rounds=3,
        key_agent_count=1,
        crowd_agent_count=1,
        crowd_batch_size=1,
        max_concurrency=2,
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


class TestDaemonManager:
    """Unit tests for DaemonManager process management."""

    def test_launch_writes_pid_file(
        self, output_dir: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """launch() serializes config/personas and writes PID file."""
        # Point config output_dir at our test directory
        config = config.model_copy(update={"output_dir": str(output_dir)})
        manager = DaemonManager(output_dir)
        pid = manager.launch(config, personas)

        # PID file should exist with a valid integer
        pid_path = output_dir / PID_FILE
        assert pid_path.exists()
        assert int(pid_path.read_text().strip()) == pid
        assert pid > 0

        # Config and personas JSON should be serialized
        assert (output_dir / ".daemon_config.json").exists()
        assert (output_dir / ".daemon_personas.json").exists()

        # Clean up the spawned process
        manager.stop()

    def test_is_running_true_for_live_process(self, output_dir: Path) -> None:
        """is_running() returns True when the PID points to a live process."""
        manager = DaemonManager(output_dir)

        # Use our own PID as a stand-in for "live process"
        pid_path = output_dir / PID_FILE
        pid_path.write_text(str(os.getpid()), encoding="utf-8")

        assert manager.is_running() is True

    def test_is_running_false_for_stale_pid(self, output_dir: Path) -> None:
        """is_running() returns False when PID file has a dead process."""
        manager = DaemonManager(output_dir)

        # Write a PID that doesn't exist (very high number)
        pid_path = output_dir / PID_FILE
        pid_path.write_text("999999999", encoding="utf-8")

        assert manager.is_running() is False

    def test_is_running_false_no_pid_file(self, output_dir: Path) -> None:
        """is_running() returns False when no PID file exists."""
        manager = DaemonManager(output_dir)
        assert manager.is_running() is False

    def test_stop_sends_sigterm(self, output_dir: Path) -> None:
        """stop() sends SIGTERM to the daemon process."""
        manager = DaemonManager(output_dir)

        # Spawn a sleep process as a stand-in
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        pid_path = output_dir / PID_FILE
        pid_path.write_text(str(proc.pid), encoding="utf-8")

        assert manager.is_running() is True
        manager.stop()

        # Process should be dead now
        proc.wait(timeout=2)
        assert manager.is_running() is False
        assert not pid_path.exists()

    def test_stop_noop_when_already_stopped(self, output_dir: Path) -> None:
        """stop() is a no-op when process is already dead."""
        manager = DaemonManager(output_dir)

        # Write stale PID
        pid_path = output_dir / PID_FILE
        pid_path.write_text("999999999", encoding="utf-8")

        # Should not raise
        manager.stop()
        assert not pid_path.exists()

    def test_stop_noop_when_no_pid(self, output_dir: Path) -> None:
        """stop() is a no-op when no PID file exists."""
        manager = DaemonManager(output_dir)
        manager.stop()  # No exception

    def test_get_pid_returns_none_when_missing(self, output_dir: Path) -> None:
        """get_pid() returns None when PID file doesn't exist."""
        manager = DaemonManager(output_dir)
        assert manager.get_pid() is None

    def test_get_pid_returns_int(self, output_dir: Path) -> None:
        """get_pid() returns the PID as an integer."""
        manager = DaemonManager(output_dir)
        pid_path = output_dir / PID_FILE
        pid_path.write_text("12345", encoding="utf-8")
        assert manager.get_pid() == 12345


class TestDaemonMainSubprocess:
    """Integration test — spawns actual daemon subprocess and verifies behavior."""

    def test_daemon_main_runs_simulation(
        self, tmp_path: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """End-to-end: daemon subprocess runs simulation, emits events, clears checkpoint."""
        output_dir = tmp_path / "sim_output"
        output_dir.mkdir()
        config = config.model_copy(update={"output_dir": str(output_dir)})

        # Serialize config and personas
        config_path = output_dir / ".daemon_config.json"
        personas_path = output_dir / ".daemon_personas.json"

        config_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        personas_dict = {k: v.model_dump(mode="json") for k, v in personas.items()}
        personas_path.write_text(json.dumps(personas_dict, indent=2), encoding="utf-8")

        # Run daemon subprocess directly (not detached — we want to wait)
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
            cwd=str(tmp_path),
            env=_SUBPROCESS_ENV,
        )

        # Wait for completion with timeout
        stdout, stderr = proc.communicate(timeout=30)

        # Daemon should exit cleanly
        assert proc.returncode == 0, f"Daemon failed:\nstdout={stdout.decode()}\nstderr={stderr.decode()}"

        # Events should have been written
        events = CLIStreamer.read_last_n(output_dir, 100)
        assert len(events) > 0

        # Should have round_start and round_complete events
        event_types = [e["type"] for e in events]
        assert "round_start" in event_types
        assert "round_complete" in event_types
        assert "simulation_complete" in event_types

        # Checkpoint should be cleared on natural completion
        assert not (output_dir / ".checkpoint.json").exists()

        # PID file should be cleaned up
        assert not (output_dir / PID_FILE).exists()

    def test_daemon_exits_on_invalid_config(self, tmp_path: Path) -> None:
        """Daemon exits with code 1 when config JSON is invalid."""
        output_dir = tmp_path / "sim_output"
        output_dir.mkdir()

        config_path = output_dir / ".daemon_config.json"
        personas_path = output_dir / ".daemon_personas.json"

        # Write invalid JSON for config
        config_path.write_text("not valid json {{{", encoding="utf-8")
        personas_path.write_text("{}", encoding="utf-8")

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

        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 1

    def test_daemon_graceful_shutdown_on_sigterm(
        self, tmp_path: Path, config: SimulationConfig, personas: dict[str, AgentPersona]
    ) -> None:
        """Daemon handles SIGTERM gracefully — emits shutdown event and checkpoints."""
        output_dir = tmp_path / "sim_output"
        output_dir.mkdir()

        # Use many rounds so daemon stays alive long enough to receive signal
        config = config.model_copy(update={
            "output_dir": str(output_dir),
            "max_rounds": 50,
        })

        config_path = output_dir / ".daemon_config.json"
        personas_path = output_dir / ".daemon_personas.json"

        config_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        personas_dict = {k: v.model_dump(mode="json") for k, v in personas.items()}
        personas_path.write_text(json.dumps(personas_dict, indent=2), encoding="utf-8")

        # Use latency so daemon doesn't finish all rounds before SIGTERM arrives
        slow_env = {**_SUBPROCESS_ENV, "MIRRORFISH_MOCK_LATENCY_MS": "100"}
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
            env=slow_env,
        )

        # Wait for at least one event to appear (daemon is running)
        deadline = time.time() + 15
        events_path = output_dir / ".events.jsonl"
        while time.time() < deadline:
            if events_path.exists() and events_path.stat().st_size > 0:
                break
            time.sleep(0.2)

        # Send SIGTERM — daemon should be alive due to latency
        proc.send_signal(signal.SIGTERM)

        # Wait for exit
        stdout, stderr = proc.communicate(timeout=10)

        # Should exit cleanly (code 0) — signal handler catches SIGTERM
        assert proc.returncode == 0, f"Expected 0, got {proc.returncode}\nstderr={stderr.decode()}"

        # Should have shutdown event from signal handler
        events = CLIStreamer.read_last_n(output_dir, 100)
        event_types = [e["type"] for e in events]
        assert "shutdown" in event_types

        # PID file should be cleaned up
        assert not (output_dir / PID_FILE).exists()
