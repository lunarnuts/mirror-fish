"""CLI integration tests for the full persona generation pipeline.

Verifies: prompt → SeedAgent → ResearchAgent → PersonaGenerator → output files.
"""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from mirrorfish.cli import cli


class TestPersonaCLI:
    """End-to-end CLI tests: full pipeline produces persona output files."""

    def test_run_produces_persona_files(self, tmp_path: Path):
        """mirrorfish run --provider mock produces persona .md files in output dir."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "run",
                "Austin TX tech growth impact",
                "--provider",
                "mock",
                "--output-dir",
                str(tmp_path),
                "--skip-confirm",
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert "Personas generated" in result.output

        # personas/ subdirectory exists with .md files
        personas_dir = tmp_path / "personas"
        assert personas_dir.exists(), "personas/ directory not created"
        md_files = list(personas_dir.glob("*.md"))
        assert len(md_files) > 0, "No persona .md files generated"

    def test_crowd_archetypes_md_exists(self, tmp_path: Path):
        """crowd-archetypes.md exists and is non-empty."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "run",
                "Austin TX demographics",
                "--provider",
                "mock",
                "--output-dir",
                str(tmp_path),
                "--skip-confirm",
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"

        archetypes_path = tmp_path / "crowd-archetypes.md"
        assert archetypes_path.exists(), "crowd-archetypes.md not written"
        content = archetypes_path.read_text()
        assert len(content) > 50, "crowd-archetypes.md is too small / empty"
        assert "# Crowd Archetypes" in content

    def test_relationship_graph_md_exists(self, tmp_path: Path):
        """relationship-graph.md exists and is non-empty."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "run",
                "Austin TX demographics",
                "--provider",
                "mock",
                "--output-dir",
                str(tmp_path),
                "--skip-confirm",
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"

        graph_path = tmp_path / "relationship-graph.md"
        assert graph_path.exists(), "relationship-graph.md not written"
        content = graph_path.read_text()
        assert len(content) > 50, "relationship-graph.md is too small / empty"

    def test_full_pipeline_exit_code_zero(self, tmp_path: Path):
        """CLI exits cleanly with code 0 and prints all success messages."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "run",
                "Test pipeline prompt",
                "--provider",
                "mock",
                "--output-dir",
                str(tmp_path),
                "--skip-confirm",
            ],
        )

        assert result.exit_code == 0, f"CLI failed (exit={result.exit_code}): {result.output}"
        assert "Seed generated" in result.output
        assert "Distribution parameters generated" in result.output
        assert "Personas generated" in result.output

    def test_persona_parse_error_shows_friendly_message(self, tmp_path: Path, monkeypatch):
        """PersonaParseError is caught and shows a user-friendly message."""
        from mirrorfish.pipeline.persona_gen import PersonaGenerator, PersonaParseError

        original_generate = PersonaGenerator.generate

        async def failing_generate(self, seed, dist_params):
            raise PersonaParseError(
                "Failed after retry",
                raw_content="invalid json garbage",
            )

        monkeypatch.setattr(PersonaGenerator, "generate", failing_generate)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "run",
                "Test persona error",
                "--provider",
                "mock",
                "--output-dir",
                str(tmp_path),
            ],
        )

        assert result.exit_code == 1
        assert "Failed to parse persona response" in result.output
