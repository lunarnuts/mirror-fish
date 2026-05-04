"""Factory for building pre-wired (RoundController, WorkerPool) pairs.

Eliminates private-attribute monkey-patching by centralizing the circular
dependency resolution between RoundController (needs pool) and WorkerPool
(needs controller.result_callback) in a single function.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.round_controller import RoundController

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.engine.context_builder import ContextBuilder
    from mirrorfish.engine.queue import GlobalQueue
    from mirrorfish.engine.stop_signal import StopSignal
    from mirrorfish.models import AgentPersona, AgentTask, WorkItem
    from mirrorfish.providers.base import LLMProvider, LLMResponse, ResultCallback


def build_simulation_stack(
    *,
    config: SimulationConfig,
    queue: GlobalQueue,
    provider: LLMProvider,
    context_builder: ContextBuilder,
    personas: dict[str, AgentPersona],
    stop_signal: StopSignal | None = None,
    task_resolver: Callable[[WorkItem], Awaitable[AgentTask]] | None = None,
    result_callback_wrapper: Callable[[ResultCallback], ResultCallback] | None = None,
) -> tuple[RoundController, WorkerPool]:
    """Build a pre-wired (RoundController, WorkerPool) pair.

    Resolves the circular dependency: RoundController needs pool for
    start/stop lifecycle; WorkerPool needs controller.result_callback
    for result delivery.

    Args:
        config: Simulation configuration.
        queue: Global work queue.
        provider: LLM provider instance.
        context_builder: Builds AgentTasks from WorkItems.
        personas: Persona registry dict (agent_id → AgentPersona).
        stop_signal: Optional convergence/round-cap stop logic.
        task_resolver: Optional custom task resolver. Defaults to
            context_builder.build_task.
        result_callback_wrapper: Optional function that wraps the
            controller's result_callback (e.g. for token interception
            in DryRun). Receives the raw callback and returns a wrapped
            version.

    Returns:
        Tuple of (controller, pool), fully wired and ready to use.
    """
    resolver = task_resolver if task_resolver is not None else context_builder.build_task

    # Step 1: Create controller with pool=None (temporary)
    controller = RoundController(
        config=config,
        queue=queue,
        pool=None,  # type: ignore[arg-type]
        context_builder=context_builder,
        personas=personas,
        stop_signal=stop_signal,
    )

    # Step 2: Determine the result callback for the pool
    callback = controller.result_callback
    if result_callback_wrapper is not None:
        callback = result_callback_wrapper(callback)

    # Step 3: Create pool with the final callback
    pool = WorkerPool(
        config=config,
        queue=queue,
        provider=provider,
        task_resolver=resolver,
        result_callback=callback,
    )

    # Step 4: Wire pool back onto controller (factory owns this coupling)
    controller._pool = pool

    return controller, pool
