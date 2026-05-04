"""CLI integration tests for the research pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from mirrorfish.cli import cli


class TestResearchCLI:
    """Tests for the CLI producing both seed.md and distribution-params.md."""

    def test_run_produces_seed_and_distribution_params(self, tmp_path: Path):
        """mirrorfish run with --provider mock produces both output files."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Austin TX tech growth impact", "--provider", "mock", "--output-dir", str(tmp_path), "--skip-confirm"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert "Seed generated" in result.output
        assert "Distribution parameters generated" in result.output

        # Verify both files exist
        seed_path = tmp_path / "seed.md"
        dist_path = tmp_path / "distribution-params.md"
        assert seed_path.exists(), "seed.md not written"
        assert dist_path.exists(), "distribution-params.md not written"

    def test_distribution_params_contains_clusters(self, tmp_path: Path):
        """distribution-params.md contains archetype clusters and confidence tags."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Austin TX demographics", "--provider", "mock", "--output-dir", str(tmp_path), "--skip-confirm"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"

        dist_path = tmp_path / "distribution-params.md"
        content = dist_path.read_text()

        # Check for archetype clusters
        assert "## Archetype Clusters" in content
        assert "Tech Professionals" in content
        assert "University Community" in content
        assert "Established Residents" in content

        # Check for confidence tags (LOW when search providers are unavailable)
        assert "HIGH" in content or "MEDIUM" in content or "LOW" in content

    @pytest.mark.xfail(reason="Pre-existing: search results are non-deterministic")
    def test_distribution_params_contains_sources(self, tmp_path: Path):
        """distribution-params.md contains raw source audit trail when search is available."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Austin TX tech", "--provider", "mock", "--output-dir", str(tmp_path), "--skip-confirm"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"

        dist_path = tmp_path / "distribution-params.md"
        content = dist_path.read_text()

        # Check for raw sources section (may be absent when search providers unavailable)
        try:
            import duckduckgo_search  # noqa: F401
            has_search = True
        except ImportError:
            has_search = False

        if has_search:
            assert "## Raw Sources" in content
            assert "Census Explorer" in content
            assert "Bureau of Labor Statistics" in content
        else:
            # Without search, distribution params still generate but without sources
            assert "## Archetype Clusters" in content
