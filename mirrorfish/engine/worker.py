"""Stateless worker that processes tasks from the GlobalQueue.

Each Worker is an asyncio task that runs a loop:
    pop work item → resolve to AgentTask → call provider → invoke result callback.

Critical design invariant: **no instance state persists between iterations**.
The worker holds no reference to prior task data, context, or results. This
eliminates context bleed between agents (R005).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from mirrorfish.providers.base import LLMResponse, ProviderError, ResultCallback

if TYPE_CHECKING:
    from mirrorfish.engine.queue import GlobalQueue
    from mirrorfish.models import AgentTask, WorkItem
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class Worker:
    """Stateless async worker that processes items from the global queue.

    The worker pops a WorkItem, resolves it into a full AgentTask via the
    task_resolver callback, sends it to the LLM provider, and passes the
    result to the result_callback. No task data is retained between iterations.

    Attributes:
        worker_id: Unique identifier for this worker.
        tasks_completed: Count of successfully processed tasks.
        tasks_failed: Count of tasks that raised ProviderError.
        is_running: Whether the worker loop is active.
    """

    def __init__(
        self,
        worker_id: str,
        queue: GlobalQueue,
        provider: LLMProvider,
        task_resolver: Callable[[WorkItem], Awaitable[AgentTask]],
        result_callback: ResultCallback,
    ) -> None:
        self._worker_id = worker_id
        self._queue = queue
        self._provider = provider
        self._task_resolver = task_resolver
        self._result_callback = result_callback
        self._running = False
        self._tasks_completed = 0
        self._tasks_failed = 0

    @property
    def worker_id(self) -> str:
        """Unique identifier for this worker."""
        return self._worker_id

    @property
    def tasks_completed(self) -> int:
        """Number of tasks successfully processed."""
        return self._tasks_completed

    @property
    def tasks_failed(self) -> int:
        """Number of tasks that resulted in a ProviderError."""
        return self._tasks_failed

    @property
    def is_running(self) -> bool:
        """Whether the worker loop is currently active."""
        return self._running

    async def run(self) -> None:
        """Main processing loop — runs until stop() is called or cancelled.

        Each iteration:
        1. Pop a WorkItem from the queue (blocks until available).
        2. Resolve it to an AgentTask via task_resolver.
        3. Call provider.generate() to get an LLMResponse.
        4. Invoke result_callback with the WorkItem and response.

        On ProviderError: logs the error, increments tasks_failed, continues.
        On CancelledError: exits cleanly.
        """
        self._running = True
        logger.info("Worker %s started", self._worker_id)

        try:
            while self._running:
                # Pop blocks until a work item is available
                work_item: WorkItem = await self._queue.pop()

                try:
                    # Resolve into full AgentTask (fresh each iteration — no carryover)
                    agent_task: AgentTask = await self._task_resolver(work_item)

                    # Call provider
                    response: LLMResponse = await self._provider.generate(agent_task)

                    # Deliver result
                    await self._result_callback(work_item, response)

                    self._tasks_completed += 1
                    logger.debug(
                        "Worker %s completed work_item %s",
                        self._worker_id,
                        work_item.id,
                    )
                except ProviderError as exc:
                    self._tasks_failed += 1
                    logger.warning(
                        "Worker %s failed work_item %s: %s",
                        self._worker_id,
                        work_item.id,
                        exc,
                    )
                    # Worker continues — no crash-loop
        except asyncio.CancelledError:
            logger.info("Worker %s cancelled", self._worker_id)
        finally:
            self._running = False
            logger.info("Worker %s stopped", self._worker_id)

    async def stop(self) -> None:
        """Signal the worker to exit its processing loop."""
        self._running = False
