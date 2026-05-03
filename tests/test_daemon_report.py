"""Tests that _daemon_main produces report.md and report.html after simulation.

Verifies the report generation wiring added in S14/T02.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.stream import CLIStreamer, EVENTS_FILE
from mirrorfish.models import AgentPersona, Opinion

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_SUBPROCESS_ENV = {
    **os.environ,
    "PYTHONPATH": PROJECT_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
}


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Temporary output directory for lifecycle tests."""
    d = tmp_path / "sim_output"
    d.mkdir()
    return d


@pytest.fixture
def config(output_dir: Path) -> SimulationConfig:
    """Minimal simulation config — 3 rounds with mock provider."""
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


class TestDaemonReportGeneration:
    """Verify daemon produces report.md and report.html after simulation completes."""

    def test_daemon_produces_report_files(
        self,
        output_dir: Path,
        config: SimulationConfig,
        personas: dict[str, AgentPersona],
    ) -> None:
        """Run daemon to natural completion (3 rounds) — report files must exist."""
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

        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, (
            f"Daemon exited with {proc.returncode}\n"
            f"stdout: {stdout.decode()}\nstderr: {stderr.decode()}"
        )

        # report.md must exist and contain content
        report_md = output_dir / "report.md"
        assert report_md.exists(), f"report.md not found in {output_dir}"
        md_content = report_md.read_text(encoding="utf-8")
        assert "Simulation Report" in md_content
        assert len(md_content) > 100, "report.md is suspiciously short"

        # report.html must exist and be valid HTML
        report_html = output_dir / "report.html"
        assert report_html.exists(), f"report.html not found in {output_dir}"
        html_content = report_html.read_text(encoding="utf-8")
        assert "<html" in html_content.lower()
        assert len(html_content) > 500, "report.html is suspiciously short"

    def test_daemon_emits_report_generated_event(
        self,
        output_dir: Path,
        config: SimulationConfig,
        personas: dict[str, AgentPersona],
    ) -> None:
        """After report generation, a 'report_generated' event is emitted."""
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

        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, (
            f"Daemon exited with {proc.returncode}\n"
            f"stderr: {stderr.decode()}"
        )

        # Check events for report_generated
        events = CLIStreamer.read_last_n(output_dir, 100)
        event_types = [e.get("type") for e in events]
        assert "report_generated" in event_types, (
            f"Expected 'report_generated' event, got: {event_types}"
        )

        # The event should include the report path
        report_events = [e for e in events if e.get("type") == "report_generated"]
        assert len(report_events) == 1
        assert "report.html" in report_events[0].get("report_path", "")

    def test_report_generated_after_simulation_complete(
        self,
        output_dir: Path,
        config: SimulationConfig,
        personas: dict[str, AgentPersona],
    ) -> None:
        """report_generated event comes after simulation_complete in event order."""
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

        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, f"stderr: {stderr.decode()}"

        events = CLIStreamer.read_last_n(output_dir, 100)
        event_types = [e.get("type") for e in events]

        # simulation_complete must precede report_generated
        sim_idx = event_types.index("simulation_complete")
        report_idx = event_types.index("report_generated")
        assert report_idx > sim_idx, (
            f"report_generated (idx={report_idx}) should come after "
            f"simulation_complete (idx={sim_idx})"
        )


class TestDaemonReportInProcess:
    """In-process test of _daemon_main for faster execution."""

    def test_daemon_main_generates_reports(
        self,
        output_dir: Path,
        config: SimulationConfig,
        personas: dict[str, AgentPersona],
    ) -> None:
        """Call _daemon_main directly (in-process) and verify reports."""
        config_path, personas_path = _serialize_for_daemon(output_dir, config, personas)

        from mirrorfish.lifecycle.daemon import _daemon_main

        asyncio.run(_daemon_main(str(config_path), str(personas_path)))

        # Verify outputs
        assert (output_dir / "report.md").exists()
        assert (output_dir / "report.html").exists()

        # Verify event stream
        events = CLIStreamer.read_last_n(output_dir, 100)
        event_types = [e.get("type") for e in events]
        assert "simulation_complete" in event_types
        assert "report_generated" in event_types

    def test_empty_round_states_skips_report(
        self,
        output_dir: Path,
        config: SimulationConfig,
        personas: dict[str, AgentPersona],
    ) -> None:
        """If daemon is shut down before any rounds complete, no report is generated."""
        from mirrorfish.lifecycle.daemon import _generate_report
        from mirrorfish.lifecycle.stream import CLIStreamer

        streamer = CLIStreamer(output_dir)

        # Call with empty round_states
        _generate_report(
            round_states=[],
            personas=personas,
            config=config,
            stop_reason=None,
            output_dir=output_dir,
            streamer=streamer,
        )

        # No report files should be generated
        assert not (output_dir / "report.md").exists()
        assert not (output_dir / "report.html").exists()

        # No report_generated event
        events = CLIStreamer.read_last_n(output_dir, 100)
        event_types = [e.get("type") for e in events]
        assert "report_generated" not in event_types
