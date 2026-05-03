"""End-to-end CLI tests for the mirrorfish run command with SeedAgent."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from mirrorfish.cli import cli


class TestRunCommand:
    """Tests for `mirrorfish run` CLI command."""

    def test_run_with_prompt_produces_seed_md(self, tmp_path: Path) -> None:
        """Run with a valid prompt and mock provider produces seed.md."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Will AI replace software engineers by 2030?", "--provider", "mock", "--output-dir", str(tmp_path), "--skip-confirm"],
        )
        assert result.exit_code == 0, f"Unexpected error: {result.output}"
        assert "Seed generated" in result.output
        seed_file = tmp_path / "seed.md"
        assert seed_file.exists(), "seed.md not created"
        content = seed_file.read_text()
        assert len(content) > 0, "seed.md is empty"

    def test_run_with_prompt_option(self, tmp_path: Path) -> None:
        """Run with --prompt option instead of positional arg."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "--prompt", "Test scenario about climate policy", "--provider", "mock", "--output-dir", str(tmp_path), "--skip-confirm"],
        )
        assert result.exit_code == 0, f"Unexpected error: {result.output}"
        assert "Seed generated" in result.output
        seed_file = tmp_path / "seed.md"
        assert seed_file.exists()

    def test_run_no_prompt_exits_with_error(self) -> None:
        """Run with no prompt provided exits 1 with an error message."""
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "--provider", "mock"])
        assert result.exit_code == 1
        assert "No prompt provided" in result.output

    def test_output_dir_option_respected(self, tmp_path: Path) -> None:
        """--output-dir places seed.md in the specified directory."""
        custom_dir = tmp_path / "custom_output"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Testing output dir", "--provider", "mock", "--output-dir", str(custom_dir), "--skip-confirm"],
        )
        assert result.exit_code == 0, f"Unexpected error: {result.output}"
        seed_file = custom_dir / "seed.md"
        assert seed_file.exists(), f"seed.md not in custom dir: {custom_dir}"

    def test_invalid_provider_exits_with_error(self, tmp_path: Path) -> None:
        """Invalid provider name produces user-friendly error."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Some prompt", "--provider", "nonexistent", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 1
        assert "Unknown provider" in result.output

    def test_seed_md_contains_title(self, tmp_path: Path) -> None:
        """Generated seed.md contains a title heading."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Impact of renewable energy subsidies", "--provider", "mock", "--output-dir", str(tmp_path), "--skip-confirm"],
        )
        assert result.exit_code == 0
        seed_file = tmp_path / "seed.md"
        content = seed_file.read_text()
        # MockProvider returns content that should parse into a valid SeedDocument
        assert "# " in content or "title" in content.lower()
