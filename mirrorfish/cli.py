"""Mirrorfish CLI entrypoint."""

import click


@click.group()
@click.version_option(package_name="mirrorfish")
def cli():
    """Mirrorfish — AI agent simulation and lifecycle management."""
    pass


@cli.command()
@click.argument("prompt", required=False)
@click.option("--prompt", "-p", "prompt_opt", default=None, help="Simulation prompt text.")
def run(prompt, prompt_opt):
    """Run a simulation with the given prompt."""
    click.echo("Starting simulation...")


@cli.command()
def status():
    """Show the status of the active simulation."""
    click.echo("No active simulation")


@cli.command()
@click.argument("agent_name")
def chat(agent_name):
    """Open an interactive chat with a specific agent."""
    click.echo("Chat not available")


@cli.command()
def report():
    """Generate or display the simulation report."""
    click.echo("No report available")


@cli.command()
@click.option("--event", "-e", required=True, help="Event payload to inject.")
def inject(event):
    """Inject an event into the running simulation."""
    click.echo("Event injection not available")
