"""Tests for the `mirrorfish report` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from mirrorfish.cli import cli


def _make_simulation_result(output_dir: Path) -> None:
    """Write a minimal .simulation_result.json for testing."""
    personas = {
        "agent-1": {
            "id": "agent-1",
            "name": "Alice",
            "role": "Tech Analyst",
            "background": "10 years in software engineering",
            "traits": ["analytical", "cautious"],
            "initial_opinion": {"position": "agree", "confidence": 0.7, "reasoning": "Based on trends"},
        },
        "agent-2": {
            "id": "agent-2",
            "name": "Bob",
            "role": "Industry Expert",
            "background": "Former CTO",
            "traits": ["optimistic", "experienced"],
            "initial_opinion": {"position": "disagree", "confidence": 0.6, "reasoning": "Historical precedent"},
        },
    }

    round_states = [
        {
            "round_number": 1,
            "completed_tasks": 2,
            "total_tasks": 2,
            "opinions": {
                "agent-1": {"position": "agree", "confidence": 0.7, "reasoning": "Still agree"},
                "agent-2": {"position": "disagree", "confidence": 0.6, "reasoning": "Still disagree"},
            },
            "convergence_score": 0.1,
        },
        {
            "round_number": 2,
            "completed_tasks": 2,
            "total_tasks": 2,
            "opinions": {
                "agent-1": {"position": "agree", "confidence": 0.8, "reasoning": "More evidence"},
                "agent-2": {"position": "agree", "confidence": 0.5, "reasoning": "Reconsidering"},
            },
            "convergence_score": 0.6,
        },
    ]

    config = {
        "provider": "mock",
        "model": "mock-model",
        "max_rounds": 5,
        "key_agent_count": 2,
        "crowd_agent_count": 0,
        "output_dir": str(output_dir),
        "convergence_threshold": 0.35,
        "convergence_rounds": 3,
    }

    result_data = {
        "round_states": round_states,
        "personas": personas,
        "config": config,
        "stop_reason": "convergence_reached",
    }

    result_path = output_dir / ".simulation_result.json"
    result_path.write_text(json.dumps(result_data, indent=2), encoding="utf-8")


class TestReportCommand:
    """Tests for `mirrorfish report` CLI command."""

    def test_report_generates_files(self, tmp_path: Path) -> None:
        """Report command generates report.md and report.html from simulation result."""
        _make_simulation_result(tmp_path)

        runner = CliRunner()
        result = runner.invoke(cli, ["report", "--output-dir", str(tmp_path)])

        assert result.exit_code == 0, f"Unexpected error: {result.output}"
        assert "Report regenerated successfully" in result.output

        # Verify files created
        report_md = tmp_path / "report.md"
        assert report_md.exists(), "report.md not created"
        assert "# Simulation Report" in report_md.read_text()

        report_html = tmp_path / "report.html"
        assert report_html.exists(), "report.html not created"
        html_content = report_html.read_text()
        assert "<html" in html_content or "<!DOCTYPE" in html_content.lower()

    def test_report_nonexistent_dir_exits_with_error(self) -> None:
        """Report command exits with error if directory doesn't exist."""
        runner = CliRunner()
        result = runner.invoke(cli, ["report", "--output-dir", "/nonexistent/path"])

        assert result.exit_code == 1
        assert "does not exist" in result.output

    def test_report_no_simulation_result_exits_with_error(self, tmp_path: Path) -> None:
        """Report command exits with error if .simulation_result.json is missing."""
        runner = CliRunner()
        result = runner.invoke(cli, ["report", "--output-dir", str(tmp_path)])

        assert result.exit_code == 1
        assert "No simulation result found" in result.output

    def test_report_corrupt_json_exits_with_error(self, tmp_path: Path) -> None:
        """Report command exits with error if .simulation_result.json is malformed."""
        (tmp_path / ".simulation_result.json").write_text("not valid json{", encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(cli, ["report", "--output-dir", str(tmp_path)])

        assert result.exit_code == 1
        assert "Failed to read simulation result" in result.output

    def test_report_invalid_data_exits_with_error(self, tmp_path: Path) -> None:
        """Report command exits with error if simulation data fails validation."""
        # Valid JSON but missing required fields
        (tmp_path / ".simulation_result.json").write_text(
            json.dumps({"round_states": [{"bad": "data"}], "personas": {}, "config": {}}),
            encoding="utf-8",
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["report", "--output-dir", str(tmp_path)])

        assert result.exit_code == 1
        assert "Failed to parse simulation data" in result.output

    def test_report_default_output_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Report command defaults to mirrorfish_output if --output-dir not specified."""
        # Create mirrorfish_output in the working directory
        monkeypatch.chdir(tmp_path)
        default_dir = tmp_path / "mirrorfish_output"
        default_dir.mkdir()
        _make_simulation_result(default_dir)

        runner = CliRunner()
        result = runner.invoke(cli, ["report"])

        assert result.exit_code == 0, f"Unexpected error: {result.output}"
        assert "Report regenerated successfully" in result.output
        assert (default_dir / "report.md").exists()
        assert (default_dir / "report.html").exists()
