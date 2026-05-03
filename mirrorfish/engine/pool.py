"""Worker pool with dynamic scaling and aggregate statistics.

The WorkerPool manages N stateless Workers as asyncio tasks, supports
scaling up/down at runtime, and exposes PoolStats for observability.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mirrorfish.engine.worker import Worker
from mirrorfish.providers.base import ResultCallback

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.engine.queue import GlobalQueue
    from mirrorfish.models import AgentTask, WorkItem
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PoolStats:
    """Aggregate statistics for the worker pool.

    Attributes:
        active_workers: Number of workers currently running.
        total_completed: Sum of tasks_completed across all workers.
        total_failed: Sum of tasks_failed across all workers.
        queue_depth: Current number of items in the queue.
    """

    active_workers: int
    total_completed: int
    total_failed: int
    queue_depth: int


class WorkerPool:
    """Manages a pool of stateless Workers backed by asyncio tasks.

    Supports starting N workers, stopping all workers cleanly, and
    dynamically scaling to a target worker count.

    Usage::

        pool = WorkerPool(config, queue, provider, resolver, callback)
        await pool.start()        # spawns config.max_concurrency workers
        await pool.scale(10)      # scale up to 10
        await pool.stop()         # clean shutdown
    """

    def __init__(
        self,
        config: SimulationConfig,
        queue: GlobalQueue,
        provider: LLMProvider,
        task_resolver: Callable[[WorkItem], Awaitable[AgentTask]],
        result_callback: ResultCallback,
    ) -> None:
        self._config = config
        self._queue = queue
        self._provider = provider
        self._task_resolver = task_resolver
        self._result_callback = result_callback

        self._workers: list[Worker] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._next_worker_id: int = 0
        self._retired_completed: int = 0
        self._retired_failed: int = 0

    def _make_worker_id(self) -> str:
        """Generate a unique worker ID."""
        wid = f"worker-{self._next_worker_id}"
        self._next_worker_id += 1
        return wid

    @property
    def active_workers(self) -> int:
        """Number of workers currently running."""
        return sum(1 for w in self._workers if w.is_running)

    @property
    def stats(self) -> PoolStats:
        """Aggregate pool statistics."""
        return PoolStats(
            active_workers=self.active_workers,
            total_completed=self._retired_completed + sum(
                w.tasks_completed for w in self._workers
            ),
            total_failed=self._retired_failed + sum(
                w.tasks_failed for w in self._workers
            ),
            queue_depth=self._queue.size(),
        )

    async def start(self, num_workers: int | None = None) -> None:
        """Spawn workers and begin processing.

        Args:
            num_workers: Number of workers to start. Defaults to
                config.max_concurrency.
        """
        count = num_workers if num_workers is not None else self._config.max_concurrency
        logger.info("Starting worker pool with %d workers", count)

        for _ in range(count):
            self._spawn_worker()

    async def stop(self) -> None:
        """Stop all workers and cancel their asyncio tasks cleanly."""
        logger.info("Stopping worker pool (%d workers)", len(self._workers))

        # Signal all workers to stop
        for worker in self._workers:
            await worker.stop()

        # Cancel asyncio tasks (unblocks workers stuck on queue.pop)
        for task in self._tasks:
            if not task.done():
                task.cancel()

        # Await all tasks to finish (suppress CancelledError)
        if self._tasks:
            results = await asyncio.gather(*self._tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    logger.warning("Worker task raised during stop: %s", result)

        # Accumulate stats from workers being retired
        for worker in self._workers:
            self._retired_completed += worker.tasks_completed
            self._retired_failed += worker.tasks_failed

        self._workers.clear()
        self._tasks.clear()
        logger.info("Worker pool stopped")

    async def scale(self, target: int) -> None:
        """Scale the pool to the target number of workers.

        If target > current: spawn additional workers.
        If target < current: stop and remove excess workers (most recently added first).

        Args:
            target: Desired number of active workers.
        """
        current = len(self._workers)

        if target > current:
            # Scale up
            for _ in range(target - current):
                self._spawn_worker()
            logger.info("Scaled pool up: %d → %d workers", current, target)
        elif target < current:
            # Scale down — remove from the end (newest first)
            to_remove = current - target
            removed_workers = self._workers[-to_remove:]
            removed_tasks = self._tasks[-to_remove:]

            # Signal stop
            for worker in removed_workers:
                await worker.stop()

            # Cancel tasks
            for task in removed_tasks:
                if not task.done():
                    task.cancel()

            # Await cleanup
            if removed_tasks:
                await asyncio.gather(*removed_tasks, return_exceptions=True)

            # Accumulate stats from removed workers
            for worker in removed_workers:
                self._retired_completed += worker.tasks_completed
                self._retired_failed += worker.tasks_failed

            # Trim lists
            self._workers = self._workers[:target]
            self._tasks = self._tasks[:target]
            logger.info("Scaled pool down: %d → %d workers", current, target)

    def _spawn_worker(self) -> None:
        """Create a Worker and spawn its run() as an asyncio task."""
        worker = Worker(
            worker_id=self._make_worker_id(),
            queue=self._queue,
            provider=self._provider,
            task_resolver=self._task_resolver,
            result_callback=self._result_callback,
        )
        task = asyncio.create_task(worker.run(), name=f"pool-{worker.worker_id}")
        self._workers.append(worker)
        self._tasks.append(task)
