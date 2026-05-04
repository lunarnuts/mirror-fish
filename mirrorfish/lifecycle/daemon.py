"""Daemon process manager and signal-aware simulation entry point.

DaemonManager launches the simulation as a detached subprocess
(start_new_session=True) that survives terminal close. The daemon_main
function is the subprocess entry point — it composes the engine components,
handles SIGTERM/SIGINT for graceful shutdown, and checkpoints per round.

Run as: python -m mirrorfish.lifecycle.daemon --config-path <path> --personas-path <path>
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Event as ThreadingEvent
from typing import TYPE_CHECKING

from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.engine.confidence import ConfidenceTracker
from mirrorfish.engine.adversarial import assign_camps, get_tension_instruction
from mirrorfish.engine.event_injector import EventInjector
from mirrorfish.engine.stance import StanceExtractor
from mirrorfish.lifecycle.checkpoint import CheckpointManager
from mirrorfish.lifecycle.stream import CLIStreamer
from mirrorfish.memory import MemoryStore, SlidingWindow, create_memory_provider, create_quote_provider
from mirrorfish.memory.schemas import RoundMemory

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.models import AgentPersona

logger = logging.getLogger(__name__)

PID_FILE = ".mirrorfish.pid"
STDOUT_LOG = ".daemon.stdout.log"
STDERR_LOG = ".daemon.stderr.log"


class DaemonManager:
    """Launches, monitors, and stops the daemon simulation subprocess.

    The daemon is spawned via `python -m mirrorfish.lifecycle.daemon`
    with start_new_session=True so it survives terminal close.
    Config and personas are serialized to JSON files before launch.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self._pid_path = self.output_dir / PID_FILE

    def launch(self, config: "SimulationConfig", personas: dict[str, "AgentPersona"], graph=None) -> int:
        """Serialize config/personas/graph to disk and spawn daemon subprocess.

        Returns the PID of the launched daemon process.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Serialize config and personas to JSON for subprocess to load
        config_path = self.output_dir / ".daemon_config.json"
        personas_path = self.output_dir / ".daemon_personas.json"

        config_path.write_text(
            config.model_dump_json(indent=2), encoding="utf-8"
        )
        personas_dict = {k: v.model_dump(mode="json") for k, v in personas.items()}
        personas_path.write_text(
            json.dumps(personas_dict, indent=2), encoding="utf-8"
        )

        # Serialize relationship graph if available
        if graph is not None:
            graph_path = self.output_dir / ".daemon_graph.json"
            graph_path.write_text(
                json.dumps(graph.to_dict(), indent=2), encoding="utf-8"
            )

        # Open log files for stdout/stderr
        stdout_log = open(self.output_dir / STDOUT_LOG, "a", encoding="utf-8")
        stderr_log = open(self.output_dir / STDERR_LOG, "a", encoding="utf-8")

        # Spawn daemon subprocess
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
            start_new_session=True,
            stdout=stdout_log,
            stderr=stderr_log,
            cwd=str(self.output_dir.parent) if self.output_dir.parent.exists() else None,
        )

        # Write PID file
        self._pid_path.write_text(str(proc.pid), encoding="utf-8")

        logger.info("Daemon launched: PID=%d, output_dir=%s", proc.pid, self.output_dir)
        return proc.pid

    def is_running(self) -> bool:
        """Check if the daemon process is alive by probing with signal 0."""
        pid = self.get_pid()
        if pid is None:
            return False
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ProcessLookupError):
            return False

    def stop(self) -> None:
        """Stop the daemon process gracefully.

        Sends SIGTERM, waits up to 5 seconds, then escalates to SIGKILL.
        No-op if the process is already stopped.
        """
        pid = self.get_pid()
        if pid is None:
            return

        # Check if actually running
        try:
            os.kill(pid, 0)
        except (OSError, ProcessLookupError):
            # Already dead — clean up PID file
            self._pid_path.unlink(missing_ok=True)
            return

        # Send SIGTERM for graceful shutdown
        try:
            os.kill(pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            self._pid_path.unlink(missing_ok=True)
            return

        # Wait up to 5 seconds for process to exit
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
                time.sleep(0.1)
            except (OSError, ProcessLookupError):
                # Process exited
                self._pid_path.unlink(missing_ok=True)
                return

        # Escalate to SIGKILL
        try:
            os.kill(pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass

        self._pid_path.unlink(missing_ok=True)

    def get_pid(self) -> int | None:
        """Read PID from the PID file, or None if absent/invalid."""
        try:
            text = self._pid_path.read_text(encoding="utf-8").strip()
            return int(text)
        except (FileNotFoundError, ValueError):
            return None


# ---------------------------------------------------------------------------
# Daemon entry point (runs inside the spawned subprocess)
# ---------------------------------------------------------------------------

_shutdown_event = ThreadingEvent()


def _signal_handler(signum: int, frame: object) -> None:
    """Handle SIGTERM/SIGINT by setting the shutdown event."""
    _shutdown_event.set()


def _save_simulation_result(
    round_states: list,
    personas: dict,
    config: "SimulationConfig",
    stop_reason: str | None,
    output_dir: Path,
) -> None:
    """Persist simulation result to .simulation_result.json for later report regeneration.

    Contains serialized round_states, personas, config, and stop_reason — everything
    the report command needs to rebuild report.md and report.html from disk.
    """
    try:
        from mirrorfish.models import RoundState

        result_data = {
            "round_states": [
                rs.model_dump(mode="json") if isinstance(rs, RoundState) else rs
                for rs in round_states
            ],
            "personas": {
                k: v.model_dump(mode="json") if hasattr(v, "model_dump") else v
                for k, v in personas.items()
            },
            "config": config.model_dump(mode="json") if hasattr(config, "model_dump") else config,
            "stop_reason": stop_reason or "unknown",
        }
        result_path = output_dir / ".simulation_result.json"
        result_path.write_text(
            json.dumps(result_data, indent=2, default=str), encoding="utf-8"
        )
        logger.info("Simulation result saved: %s", result_path)
    except Exception as e:
        logger.warning("Failed to save simulation result: %s", e)


def _generate_report(
    round_states: list,
    personas: dict,
    config: "SimulationConfig",
    stop_reason: str | None,
    output_dir: Path,
    streamer: "CLIStreamer",
) -> None:
    """Generate report.md and report.html after simulation completes.

    Wrapped in try/except so a report failure doesn't crash the daemon.
    Skips generation if no round_states are available.
    Also persists .simulation_result.json for offline report regeneration.
    """
    if not round_states:
        logger.info("No round states — skipping report generation")
        return

    # Persist simulation result for later report regeneration via CLI
    _save_simulation_result(round_states, personas, config, stop_reason, output_dir)

    try:
        from mirrorfish.report.html_generator import HTMLGenerator
        from mirrorfish.report.report_agent import ReportAgent

        report_agent = ReportAgent(
            round_states=round_states,
            personas=personas,
            config=config,
            stop_reason=stop_reason or "all_rounds_completed",
        )
        report = report_agent.generate_report()
        report_md = report_agent.render_markdown(report)

        report_md_path = output_dir / "report.md"
        report_md_path.write_text(
            f"# Simulation Report\n\n{report_md}", encoding="utf-8"
        )

        html_gen = HTMLGenerator(
            report=report,
            rounds=round_states,
            agents=personas,
        )
        report_html_path = output_dir / "report.html"
        html_gen.write(report_html_path)

        streamer.emit(
            "report_generated",
            report_path=str(report_html_path),
        )
        logger.info("Report generated: %s", report_html_path)
    except Exception as e:
        streamer.emit(
            "error",
            message=f"Report generation failed: {e}",
            recoverable=True,
        )
        logger.exception("Report generation failed")


async def _daemon_main(config_path: str, personas_path: str) -> None:
    """Daemon simulation loop with signal handling and checkpointing.

    This is the actual daemon code that runs inside the detached subprocess.
    """
    from mirrorfish.config import SimulationConfig
    from mirrorfish.engine.context_builder import ContextBuilder
    from mirrorfish.engine.convergence import ConvergenceDetector
    from mirrorfish.engine.pool import WorkerPool
    from mirrorfish.engine.queue import GlobalQueue
    from mirrorfish.engine.round_controller import RoundController
    from mirrorfish.engine.stop_signal import StopSignal
    from mirrorfish.models import AgentPersona
    from mirrorfish.providers import get_provider

    # Install signal handlers
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    # Ignore SIGHUP (terminal hangup)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    # Load config and personas from JSON
    try:
        config_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        config = SimulationConfig.model_validate(config_data)
    except Exception as e:
        # Write error to stderr and exit
        print(f"Failed to load config: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        personas_data = json.loads(Path(personas_path).read_text(encoding="utf-8"))
        personas = {k: AgentPersona.model_validate(v) for k, v in personas_data.items()}
    except Exception as e:
        print(f"Failed to load personas: {e}", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write PID file from daemon side (authoritative — subprocess knows its own PID)
    pid_path = output_dir / PID_FILE
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    # Set up components
    checkpoint_mgr = CheckpointManager(output_dir)
    streamer = CLIStreamer(output_dir)
    provider = get_provider(config)
    queue = GlobalQueue()

    # Set up memory subsystem
    memory_store = MemoryStore(config.output_dir)
    memory_window = SlidingWindow(
        window_size=config.memory_window_size,
        token_budget=config.token_budget // 4,
    )
    memory_provider = create_memory_provider(memory_store, memory_window)
    quote_provider = create_quote_provider(memory_store, personas)

    # Load seed.md for world state context (if available)
    seed_path = output_dir / "seed.md"
    if seed_path.exists():
        world_state = seed_path.read_text(encoding="utf-8")
    else:
        world_state = "Multi-agent deliberation simulation"

    # Load relationship graph (optional — backward compat with older runs)
    relationship_graph = None
    graph_path = output_dir / ".daemon_graph.json"
    if graph_path.exists():
        try:
            from mirrorfish.pipeline.graph import RelationshipGraph

            graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
            relationship_graph = RelationshipGraph.from_dict(graph_data)
            logger.info(
                "Relationship graph loaded: %d nodes, %d edges",
                len(relationship_graph.nodes),
                relationship_graph.edge_count,
            )
        except Exception as e:
            logger.warning("Failed to load relationship graph: %s — proceeding without it", e)
    else:
        logger.info("No .daemon_graph.json found — proceeding without relationship graph")

    # Assign adversarial camps and get tension instruction
    key_agent_ids_config = list(personas.keys())[: config.key_agent_count]
    camp_assignments = assign_camps(personas, key_agent_ids_config)
    tension_instruction = get_tension_instruction()

    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state=world_state,
        key_agent_ids=list(personas.keys())[: config.key_agent_count],
        all_agent_ids=list(personas.keys()),
        memory_provider=memory_provider,
        relationship_graph=relationship_graph,
        quote_provider=quote_provider,
        camp_assignments=camp_assignments,
        tension_instruction=tension_instruction,
    )

    # Wire stance extraction for semantic clustering
    stance_extractor = StanceExtractor(provider)

    # Wire mid-simulation event injection
    from mirrorfish.pipeline.web_search import get_search_provider
    search_provider = get_search_provider(provider)
    event_injector = EventInjector(
        provider=provider,
        search_provider=search_provider,
        event_rounds=config.event_rounds,
        stability_threshold=config.event_stability_threshold,
    )

    # Wire convergence detection + stop signal
    convergence_detector = ConvergenceDetector(
        threshold=config.convergence_threshold,
        stability_rounds=config.convergence_rounds,
    )
    stop_signal = StopSignal(
        convergence_detector=convergence_detector,
        max_rounds=config.max_rounds,
    )

    controller = RoundController(
        config=config,
        queue=queue,
        pool=None,  # type: ignore[arg-type] — pool set below after callback available
        context_builder=context_builder,
        personas=personas,
        stop_signal=stop_signal,
    )

    pool = WorkerPool(
        config=config,
        queue=queue,
        provider=provider,
        task_resolver=context_builder.build_task,
        result_callback=controller.result_callback,
    )
    # Patch pool onto controller (circular dependency resolved)
    controller._pool = pool

    # Determine starting round (resume from checkpoint if available)
    start_round = 1
    checkpoint = checkpoint_mgr.load()
    if checkpoint is not None:
        start_round = checkpoint.last_completed_round + 1
        streamer.emit("resumed", last_completed_round=checkpoint.last_completed_round)
        logger.info("Resuming from checkpoint: round %d", start_round)

    simulation_id = f"sim-{int(time.time())}"

    # Initialize ConfidenceTracker and influences history accumulator
    confidence_tracker = ConfidenceTracker()
    influences_history: list[dict[str, list[str]]] = []

    try:
        # Start the pool
        await pool.start()

        for round_number in range(start_round, config.max_rounds + 1):
            # Check shutdown signal before starting round
            if _shutdown_event.is_set():
                streamer.emit("shutdown", message="Received shutdown signal")
                # Save checkpoint at current state
                if controller.round_states:
                    checkpoint_mgr.save(
                        round_states=controller.round_states,
                        config=config,
                        simulation_id=simulation_id,
                        total_rounds=config.max_rounds,
                    )
                break

            # Emit round_start
            streamer.emit("round_start", round=round_number, total=config.max_rounds)

            # Execute round with timeout
            try:
                state = await asyncio.wait_for(
                    controller.run_round(round_number),
                    timeout=300.0,
                )
            except asyncio.TimeoutError:
                streamer.emit(
                    "error",
                    message=f"Round {round_number} timed out",
                    recoverable=False,
                )
                # Save checkpoint and exit
                if controller.round_states:
                    checkpoint_mgr.save(
                        round_states=controller.round_states,
                        config=config,
                        simulation_id=simulation_id,
                        total_rounds=config.max_rounds,
                    )
                break
            except Exception as e:
                streamer.emit(
                    "error",
                    message=f"Round {round_number} failed: {e}",
                    recoverable=False,
                )
                if controller.round_states:
                    checkpoint_mgr.save(
                        round_states=controller.round_states,
                        config=config,
                        simulation_id=simulation_id,
                        total_rounds=config.max_rounds,
                    )
                break

            # Emit round_complete
            streamer.emit(
                "round_complete",
                round=round_number,
                total=config.max_rounds,
                tasks_completed=state.completed_tasks,
            )

            # Checkpoint after every round
            checkpoint_mgr.save(
                round_states=controller.round_states,
                config=config,
                simulation_id=simulation_id,
                total_rounds=config.max_rounds,
            )

            # Write per-agent memory for this round
            key_agent_ids_list = list(personas.keys())[: config.key_agent_count]
            all_agent_ids_list = list(personas.keys())

            # Accumulate influence data from this round
            round_influences = controller.last_influences
            influences_history.append(round_influences)

            # Compute confidence deltas for this round
            confidence_deltas = confidence_tracker.compute_deltas(
                round_states=controller.round_states,
                influences_history=influences_history,
                current_round=round_number,
            )

            for agent_id, opinion in state.opinions.items():
                try:
                    # Determine agent type
                    agent_type = "key" if agent_id in key_agent_ids_list else "crowd"

                    # Compute interaction targets (deterministic — same as ContextBuilder)
                    targets = determine_interaction_targets(
                        agent_id=agent_id,
                        all_agent_ids=all_agent_ids_list,
                        round_number=round_number,
                        agent_type=agent_type,
                        relationship_graph=relationship_graph,
                        key_agent_ids=key_agent_ids_list,
                    )

                    # Format for SlidingWindow._extract_unique_interactions()
                    interactions = [f"interacted_with:{tid}" for tid in targets]

                    # Build state_changes with confidence delta and influence data
                    state_changes: dict = {}
                    agent_influences = round_influences.get(agent_id, [])
                    if agent_influences:
                        state_changes["reported_influences"] = agent_influences

                    delta_info = confidence_deltas.get(agent_id)
                    if delta_info is not None:
                        state_changes["confidence_delta"] = delta_info.delta
                        state_changes["confidence_reason"] = delta_info.reason

                    round_memory = RoundMemory(
                        agent_id=agent_id,
                        round_number=round_number,
                        opinion=opinion,
                        interactions=interactions,
                        state_changes=state_changes,
                        raw_context="",
                    )
                    memory_store.write_round(round_memory)
                except Exception as exc:
                    logger.warning(
                        "Memory write failed agent_id=%s round_number=%d: %s",
                        agent_id,
                        round_number,
                        exc,
                    )

            # Extract semantic stance labels for convergence clustering
            labels = await stance_extractor.extract(state.opinions, round_number)
            state.stance_labels = labels

            # Mid-simulation event injection
            event_text = await event_injector.maybe_inject(
                round_number, controller.round_states, world_state.split('\n')[0]
            )
            if event_text:
                context_builder.inject_event(event_text)
                state.events = [event_text]
                streamer.emit("event_injected", round_number=round_number, event_text=event_text[:200])

            # Check if should stop (convergence or round cap via stop_signal)
            if stop_signal.should_stop(state):
                streamer.emit(
                    "simulation_complete",
                    reason=stop_signal.stop_reason,
                    rounds_completed=round_number,
                )
                checkpoint_mgr.clear()
                _generate_report(
                    controller.round_states,
                    personas,
                    config,
                    stop_signal.stop_reason,
                    output_dir,
                    streamer,
                )
                break

            # Check shutdown again after round
            if _shutdown_event.is_set():
                streamer.emit("shutdown", message="Received shutdown signal after round")
                break
        else:
            # Natural completion — all rounds done
            streamer.emit(
                "simulation_complete",
                reason="all_rounds_completed",
                rounds_completed=config.max_rounds,
            )
            checkpoint_mgr.clear()
            _generate_report(
                controller.round_states,
                personas,
                config,
                "all_rounds_completed",
                output_dir,
                streamer,
            )

    except Exception as e:
        streamer.emit("error", message=f"Unexpected error: {e}", recoverable=False)
        logger.exception("Daemon crashed")
    finally:
        # Stop pool
        try:
            await pool.stop()
        except Exception:
            pass
        # Remove PID file on clean exit
        pid_path.unlink(missing_ok=True)


def daemon_main() -> None:
    """Parse CLI arguments and run the async daemon loop."""
    import argparse

    parser = argparse.ArgumentParser(description="Mirrorfish simulation daemon")
    parser.add_argument("--config-path", required=True, help="Path to config JSON")
    parser.add_argument("--personas-path", required=True, help="Path to personas JSON")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    asyncio.run(_daemon_main(args.config_path, args.personas_path))


if __name__ == "__main__":
    daemon_main()
