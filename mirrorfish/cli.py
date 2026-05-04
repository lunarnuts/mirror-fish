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
@click.option(
    "--skip-confirm",
    is_flag=True,
    default=False,
    help="Skip cost confirmation prompt (useful for CI/automation).",
)
@click.option(
    "--dry-run",
    "dry_run_flag",
    is_flag=True,
    default=False,
    help="Run one calibration round to refine cost estimate before confirmation.",
)
def run(prompt, prompt_opt, provider, output_dir, foreground, skip_confirm, dry_run_flag):
    """Run a simulation with the given prompt."""
    from mirrorfish.config import SimulationConfig
    from mirrorfish.lifecycle.daemon import DaemonManager
    from mirrorfish.pipeline.persona_gen import PersonaGenerator, PersonaParseError
    from mirrorfish.pipeline.research_agent import ResearchAgent, ResearchParseError
    from mirrorfish.pipeline.web_search import get_search_provider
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
    search_provider = get_search_provider(llm_provider)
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

    # ── Cost Estimation & Confirmation Gate ──────────────────────────────
    from mirrorfish.lifecycle.cost_estimator import CostEstimator

    estimator = CostEstimator()
    estimate = estimator.estimate(config)

    # If --dry-run, run a calibration round for refined estimate
    if dry_run_flag:
        from mirrorfish.lifecycle.dry_run import DryRun

        click.secho("Running calibration round...", fg="cyan")
        dry_runner = DryRun(config, llm_provider, personas)
        estimate = asyncio.run(dry_runner.calibrate())
        click.secho("✓ Calibration complete.", fg="green")

    # Display formatted cost estimate
    _display_cost_estimate(estimate)

    # Confirmation gate (unless --skip-confirm)
    if not skip_confirm:
        if not click.confirm("Proceed with simulation?", default=True):
            click.secho("Simulation cancelled.", fg="yellow")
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

        # Serialize relationship graph for daemon/foreground to load
        if persona_result.graph is not None:
            graph_path = Path(config.output_dir) / ".daemon_graph.json"
            graph_path.write_text(
                _json.dumps(persona_result.graph.to_dict(), indent=2), encoding="utf-8"
            )

        click.secho("Running simulation in foreground...", fg="cyan")
        asyncio.run(_daemon_main(str(config_path), str(personas_path)))
        click.secho("✓ Simulation complete.", fg="green")
    else:
        # Launch daemon (non-blocking) — daemon continues in background
        manager = DaemonManager(Path(config.output_dir))
        pid = manager.launch(config, personas, graph=persona_result.graph)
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


def _display_cost_estimate(estimate) -> None:
    """Display a formatted cost estimate box to the terminal."""
    from mirrorfish.lifecycle.cost_estimator import CostEstimate

    click.echo()
    click.secho("── Cost Estimate ──────────────────────────", bold=True)
    click.secho(
        f"  LLM calls:    {estimate.total_calls:,} "
        f"({estimate.calls_per_round}/round × "
        f"{estimate.total_calls // max(estimate.calls_per_round, 1)} rounds)"
    )
    click.secho(f"  Input tokens: ~{estimate.total_input_tokens:,}")
    click.secho(f"  Output tokens: ~{estimate.total_output_tokens:,}")
    click.secho(f"  Est. cost:    ${estimate.estimated_cost_usd:.2f} ({estimate.model})")

    # Format time nicely
    if estimate.time_minutes < 1:
        time_str = f"~{estimate.time_minutes * 60:.0f} seconds"
    else:
        time_str = f"~{estimate.time_minutes:.0f} minutes"
    click.secho(f"  Est. time:    {time_str}")
    click.secho(f"  Confidence:   {estimate.confidence}")
    click.secho("───────────────────────────────────────────", bold=True)
    click.echo()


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
@click.option(
    "--output-dir",
    default=None,
    help="Output directory of the simulation to inspect.",
)
@click.option(
    "--provider",
    default=None,
    help="LLM provider to use (mock, claude, openai). Defaults to config.",
)
def chat(agent_name, output_dir, provider):
    """Open an interactive chat with a specific agent."""
    import json as _json

    from mirrorfish.chat import AgentChat
    from mirrorfish.config import SimulationConfig
    from mirrorfish.providers import get_provider

    # Resolve output directory
    config_kwargs: dict = {}
    if provider:
        config_kwargs["provider"] = provider
    if output_dir:
        config_kwargs["output_dir"] = output_dir
    config = SimulationConfig(**config_kwargs)
    effective_output_dir = config.output_dir

    # Load personas and resolve agent_name → agent_id
    personas_path = Path(effective_output_dir) / ".daemon_personas.json"
    try:
        personas_data = _json.loads(personas_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        click.secho(
            "Error: No simulation found — run mirrorfish run first.",
            fg="red",
            err=True,
        )
        sys.exit(1)

    agent_id = _resolve_agent(agent_name, personas_data)
    if agent_id is None:
        available = list(personas_data.keys())[:10]
        click.secho(
            f"Error: Agent '{agent_name}' not found.",
            fg="red",
            err=True,
        )
        click.secho(f"Available agents: {available}", err=True)
        sys.exit(1)

    # Instantiate provider and AgentChat
    try:
        llm_provider = get_provider(config)
    except ValueError as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)

    agent_chat = AgentChat(effective_output_dir, agent_id, llm_provider)
    try:
        agent_chat.load()
    except (FileNotFoundError, KeyError) as exc:
        click.secho(f"Error loading agent: {exc}", fg="red", err=True)
        sys.exit(1)

    # Display header
    click.secho(f"\n💬 Chatting with agent: {agent_id}", fg="cyan", bold=True)
    click.secho("Type 'quit', 'exit', or press Ctrl+C to end.\n", dim=True)

    # Interactive loop
    try:
        while True:
            try:
                user_input = click.prompt("You", default="", show_default=False)
            except click.Abort:
                # Ctrl+C during prompt
                break

            # Exit conditions
            if not user_input or user_input.strip().lower() in ("quit", "exit"):
                break

            # Send message and display response
            try:
                response = asyncio.run(agent_chat.send_message(user_input))
                click.echo()
                click.secho(f"{agent_id}:", fg="green", bold=True)
                click.echo(response)
                click.echo()
            except Exception as exc:
                click.secho(f"Error: {exc}", fg="red", err=True)
    except KeyboardInterrupt:
        pass

    click.secho("\nChat ended.", dim=True)


def _resolve_agent(agent_name: str, personas_data: dict) -> str | None:
    """Resolve agent_name to agent_id.

    Resolution order:
    1. Exact ID match
    2. Case-insensitive name match
    3. Fuzzy substring match on name or role
    """
    # 1. Exact ID match
    if agent_name in personas_data:
        return agent_name

    # Build lookup structures
    from mirrorfish.models import AgentPersona

    entries: list[tuple[str, AgentPersona]] = []
    for aid, pdata in personas_data.items():
        try:
            persona = AgentPersona.model_validate(pdata)
            entries.append((aid, persona))
        except Exception:
            continue

    # 2. Case-insensitive name match
    name_lower = agent_name.lower()
    for aid, persona in entries:
        if persona.name.lower() == name_lower:
            return aid

    # 3. Fuzzy substring match on name or role
    for aid, persona in entries:
        if name_lower in persona.name.lower():
            return aid
        if hasattr(persona, "role") and persona.role and name_lower in persona.role.lower():
            return aid

    return None


@cli.command()
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(exists=False),
    default=None,
    help="Simulation output directory containing .simulation_result.json",
)
def report(output_dir):
    """Regenerate the simulation report from disk artifacts.

    Reads .simulation_result.json from the output directory and regenerates
    report.md + report.html. If --output-dir is not specified, uses the
    most recent simulation directory (./mirrorfish_output).
    """
    import json

    from mirrorfish.config import SimulationConfig
    from mirrorfish.models import AgentPersona, RoundState
    from mirrorfish.report.html_generator import HTMLGenerator
    from mirrorfish.report.report_agent import ReportAgent

    # Resolve output directory
    if output_dir is None:
        output_dir = Path("mirrorfish_output")
    else:
        output_dir = Path(output_dir)

    if not output_dir.exists():
        click.secho(
            f"Error: Output directory does not exist: {output_dir}",
            fg="red",
            err=True,
        )
        sys.exit(1)

    result_path = output_dir / ".simulation_result.json"
    if not result_path.exists():
        click.secho(
            f"Error: No simulation result found at {result_path}\n"
            "Run a simulation first, or check the --output-dir path.",
            fg="red",
            err=True,
        )
        sys.exit(1)

    # Load simulation result
    try:
        raw = json.loads(result_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        click.secho(f"Error: Failed to read simulation result: {e}", fg="red", err=True)
        sys.exit(1)

    # Parse data
    try:
        round_states = [RoundState.model_validate(rs) for rs in raw["round_states"]]
        personas = {
            k: AgentPersona.model_validate(v)
            for k, v in raw["personas"].items()
        }
        config = SimulationConfig.model_validate(raw["config"])
        stop_reason = raw.get("stop_reason", "unknown")
    except Exception as e:
        click.secho(
            f"Error: Failed to parse simulation data: {e}",
            fg="red",
            err=True,
        )
        sys.exit(1)

    # Generate report
    click.echo("Generating report...")
    report_agent = ReportAgent(
        round_states=round_states,
        personas=personas,
        config=config,
        stop_reason=stop_reason,
    )
    prediction_report = report_agent.generate_report()
    report_md = report_agent.render_markdown(prediction_report)

    # Write report.md
    report_md_path = output_dir / "report.md"
    report_md_path.write_text(
        f"# Simulation Report\n\n{report_md}", encoding="utf-8"
    )
    click.echo(f"  ✓ {report_md_path}")

    # Write report.html
    html_gen = HTMLGenerator(
        report=prediction_report,
        rounds=round_states,
        agents=personas,
    )
    report_html_path = output_dir / "report.html"
    html_gen.write(report_html_path)
    click.echo(f"  ✓ {report_html_path}")

    click.secho("\nReport regenerated successfully.", fg="green")


@cli.command()
@click.option("--event", "-e", required=True, help="Event payload to inject.")
def inject(event):
    """Inject an event into the running simulation."""
    click.echo("Event injection not available")
