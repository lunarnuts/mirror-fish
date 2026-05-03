"""Mirrorfish CLI entrypoint."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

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
@click.option(
    "--foreground",
    is_flag=True,
    default=False,
    help="Run simulation inline (no daemon) — useful for dev/testing.",
)
def run(prompt, prompt_opt, provider, output_dir, foreground):
    """Run a simulation with the given prompt."""
    from mirrorfish.config import SimulationConfig
    from mirrorfish.lifecycle.daemon import DaemonManager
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

    # Build personas dict from the generation result
    from mirrorfish.models import AgentPersona

    personas: dict[str, AgentPersona] = {}
    for p in persona_result.key_personas:
        personas[p.id] = p
    for p in persona_result.crowd_personas:
        personas[p.id] = p

    if not personas:
        click.secho("Warning: No personas produced — skipping simulation launch.", fg="yellow", err=True)
        return

    if foreground:
        # Run simulation inline (blocking) — useful for dev/testing
        from mirrorfish.lifecycle.daemon import _daemon_main

        config_path = Path(config.output_dir) / ".daemon_config.json"
        personas_path = Path(config.output_dir) / ".daemon_personas.json"
        import json as _json

        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        personas_dict = {k: v.model_dump(mode="json") for k, v in personas.items()}
        personas_path.write_text(_json.dumps(personas_dict, indent=2), encoding="utf-8")

        click.secho("Running simulation in foreground...", fg="cyan")
        asyncio.run(_daemon_main(str(config_path), str(personas_path)))
        click.secho("✓ Simulation complete.", fg="green")
    else:
        # Launch daemon (non-blocking) — daemon continues in background
        manager = DaemonManager(Path(config.output_dir))
        pid = manager.launch(config, personas)
        click.secho(f"✓ Daemon launched (PID {pid})", fg="green")
        click.secho(f"  Output: {config.output_dir}", dim=True)
        click.secho(f"  Stream: mirrorfish status --output-dir {config.output_dir}", dim=True)


@cli.command()
@click.option(
    "--output-dir",
    default=None,
    help="Output directory of the simulation to inspect.",
)
@click.option(
    "--follow/--no-follow",
    default=True,
    help="Attach and stream live events until simulation completes (default: follow).",
)
@click.option(
    "--tail",
    "tail_n",
    type=int,
    default=None,
    help="Show last N events and exit (disables follow).",
)
def status(output_dir, follow, tail_n):
    """Show the status of the active simulation."""
    from mirrorfish.config import SimulationConfig
    from mirrorfish.lifecycle.daemon import DaemonManager
    from mirrorfish.lifecycle.stream import CLIStreamer

    # Resolve output directory
    if output_dir is None:
        config = SimulationConfig()
        output_dir = config.output_dir

    out_path = Path(output_dir)

    if tail_n is not None:
        # Show last N events and exit
        events = CLIStreamer.read_last_n(out_path, tail_n)
        if not events:
            click.echo("No events found.")
            return
        for event in events:
            _print_event(event)
        return

    # Check if daemon is running
    manager = DaemonManager(out_path)
    if not manager.is_running():
        # Show last few events from history
        events = CLIStreamer.read_last_n(out_path, 10)
        if not events:
            click.echo("No active simulation.")
            return
        click.secho("Simulation not running. Last events:", fg="yellow")
        for event in events:
            _print_event(event)
        return

    pid = manager.get_pid()
    click.secho(f"Simulation running (PID {pid})", fg="green")

    if follow:
        # Stream live events
        streamer = CLIStreamer(out_path)
        # Show recent history first
        recent = CLIStreamer.read_last_n(out_path, 5)
        if recent:
            click.secho("— Recent events —", dim=True)
            for event in recent:
                _print_event(event)
            click.secho("— Live stream —", dim=True)

        try:
            async def _stream():
                async for event in streamer.tail(follow=True):
                    _print_event(event)

            asyncio.run(_stream())
        except KeyboardInterrupt:
            click.echo("\nDetached from stream.")
    else:
        events = CLIStreamer.read_last_n(out_path, 10)
        for event in events:
            _print_event(event)


def _print_event(event: dict) -> None:
    """Format and print a single JSONL event with color."""
    event_type = event.get("type", "unknown")
    ts = event.get("ts", "")

    # Short timestamp (HH:MM:SS)
    if ts and "T" in ts:
        ts_short = ts.split("T")[1][:8]
    else:
        ts_short = ts[:8] if ts else ""

    # Color by event type
    color_map = {
        "round_start": "cyan",
        "round_complete": "green",
        "simulation_complete": "bright_green",
        "shutdown": "yellow",
        "error": "red",
        "resumed": "blue",
    }
    color = color_map.get(event_type, "white")

    # Format message
    if event_type == "round_start":
        round_num = event.get("round", "?")
        total = event.get("total", "?")
        msg = f"Round {round_num}/{total} starting..."
    elif event_type == "round_complete":
        round_num = event.get("round", "?")
        total = event.get("total", "?")
        tasks = event.get("tasks_completed", 0)
        msg = f"Round {round_num}/{total} complete ({tasks} tasks)"
    elif event_type == "simulation_complete":
        reason = event.get("reason", "unknown")
        rounds = event.get("rounds_completed", "?")
        msg = f"Simulation complete: {reason} ({rounds} rounds)"
    elif event_type == "error":
        message = event.get("message", "unknown error")
        msg = f"ERROR: {message}"
    elif event_type == "shutdown":
        message = event.get("message", "shutting down")
        msg = f"Shutdown: {message}"
    elif event_type == "resumed":
        last_round = event.get("last_completed_round", "?")
        msg = f"Resumed from round {last_round}"
    else:
        msg = f"{event_type}: {event}"

    click.secho(f"[{ts_short}] {msg}", fg=color)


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
