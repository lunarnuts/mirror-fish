"""Mirrorfish CLI entrypoint."""

from __future__ import annotations

import asyncio
import sys

import click


@click.group()
@click.version_option(package_name="mirrorfish")
def cli():
    """Mirrorfish — AI agent simulation and lifecycle management."""
    pass


@cli.command()
@click.argument("prompt", required=False)
@click.option("--prompt", "-p", "prompt_opt", default=None, help="Simulation prompt text.")
@click.option(
    "--provider",
    default=None,
    help="LLM provider to use (mock, claude, openai). Defaults to config.",
)
@click.option(
    "--output-dir",
    default=None,
    help="Output directory for generated files. Overrides config default.",
)
def run(prompt, prompt_opt, provider, output_dir):
    """Run a simulation with the given prompt."""
    from mirrorfish.config import SimulationConfig
    from mirrorfish.pipeline.persona_gen import PersonaGenerator, PersonaParseError
    from mirrorfish.pipeline.research_agent import ResearchAgent, ResearchParseError
    from mirrorfish.pipeline.search import MockSearchProvider
    from mirrorfish.pipeline.seed_agent import SeedAgent, SeedParseError
    from mirrorfish.providers import get_provider
    from mirrorfish.providers.base import ProviderError

    # Resolve effective prompt: positional arg takes precedence over --prompt option
    effective_prompt = prompt or prompt_opt
    if not effective_prompt:
        click.secho("Error: No prompt provided. Pass a prompt as an argument or use --prompt.", fg="red", err=True)
        sys.exit(1)

    # Build config with overrides
    config_kwargs: dict = {}
    if provider:
        config_kwargs["provider"] = provider
    if output_dir:
        config_kwargs["output_dir"] = output_dir
    config = SimulationConfig(**config_kwargs)

    # Resolve provider
    try:
        llm_provider = get_provider(config)
    except ValueError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)

    # Run seed generation
    seed_agent = SeedAgent(llm_provider, config)
    try:
        seed_doc = asyncio.run(seed_agent.generate_from_prompt(effective_prompt))
    except ProviderError as exc:
        click.secho(f"Provider error: {exc}", fg="red", err=True)
        sys.exit(1)
    except SeedParseError as exc:
        click.secho(f"Failed to parse LLM response: {exc}", fg="red", err=True)
        sys.exit(1)

    seed_path = f"{config.output_dir}/seed.md"
    click.secho(f"✓ Seed generated: {seed_path}", fg="green")

    # Run research agent
    search_provider = MockSearchProvider()
    research_agent = ResearchAgent(llm_provider, search_provider, config)
    try:
        dist_params = asyncio.run(research_agent.research_location(seed_doc))
    except ProviderError as exc:
        click.secho(f"Provider error during research: {exc}", fg="red", err=True)
        sys.exit(1)
    except ResearchParseError as exc:
        click.secho(f"Failed to parse research response: {exc}", fg="red", err=True)
        sys.exit(1)

    dist_path = f"{config.output_dir}/distribution-params.md"
    click.secho(f"✓ Distribution parameters generated: {dist_path}", fg="green")

    # Run persona generation
    persona_gen = PersonaGenerator(llm_provider, config)
    try:
        persona_result = asyncio.run(persona_gen.generate(seed_doc, dist_params))
        persona_gen.write_output(persona_result, config.output_dir)
    except ProviderError as exc:
        click.secho(f"Provider error during persona generation: {exc}", fg="red", err=True)
        sys.exit(1)
    except PersonaParseError as exc:
        click.secho(f"Failed to parse persona response: {exc}", fg="red", err=True)
        sys.exit(1)

    click.secho(f"✓ Personas generated: {config.output_dir}/personas/", fg="green")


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
