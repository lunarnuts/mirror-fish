"""CLI smoke tests for mirrorfish."""

from click.testing import CliRunner

from mirrorfish.cli import cli


def test_help_shows_commands(cli_runner: CliRunner):
    """Invoking --help shows all subcommands."""
    result = cli_runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for cmd in ("run", "status", "chat", "report", "inject"):
        assert cmd in result.output


def test_run_help(cli_runner: CliRunner):
    """The run subcommand shows help without error."""
    result = cli_runner.invoke(cli, ["run", "--help"])
    assert result.exit_code == 0
    assert "prompt" in result.output.lower()


def test_status_command(cli_runner: CliRunner):
    """The status subcommand executes cleanly."""
    result = cli_runner.invoke(cli, ["status"])
    assert result.exit_code == 0
    assert "simulation" in result.output.lower()


def test_chat_help(cli_runner: CliRunner):
    """The chat subcommand shows help without error."""
    result = cli_runner.invoke(cli, ["chat", "--help"])
    assert result.exit_code == 0
    assert "agent" in result.output.lower()
