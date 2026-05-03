"""Global work queue with priority ordering and batch operations.

The GlobalQueue is the central dispatch mechanism for the worker pool.
Idle workers grab the next highest-priority item. Priority ordering ensures
key agent tasks (priority=1) are processed before crowd tasks (priority=0).

Implementation note on comparison safety:
    WorkItem is a Pydantic BaseModel which doesn't implement __lt__.
    We use a 3-tuple of (-priority, sequence_number, item) for the internal
    PriorityQueue. Since sequence numbers are unique and monotonically
    increasing, ties on priority are always broken by sequence number —
    the comparison never reaches the WorkItem itself. This guarantees
    FIFO ordering within the same priority level.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mirrorfish.models import WorkItem


class GlobalQueue:
    """Async priority queue that dispatches WorkItems to the worker pool.

    Higher numeric priority = higher dispatch priority (pops first).
    Equal-priority items are dispatched in FIFO (insertion) order.

    Attributes:
        total_pushed: Total number of items ever enqueued.
        total_popped: Total number of items ever dequeued.
    """

    def __init__(self, maxsize: int = 0) -> None:
        self._queue: asyncio.PriorityQueue[tuple[int, int, WorkItem]] = (
            asyncio.PriorityQueue(maxsize=maxsize)
        )
        self._seq: int = 0
        self._total_pushed: int = 0
        self._total_popped: int = 0

    @property
    def total_pushed(self) -> int:
        """Total items ever enqueued."""
        return self._total_pushed

    @property
    def total_popped(self) -> int:
        """Total items ever dequeued."""
        return self._total_popped

    def size(self) -> int:
        """Current number of items in the queue."""
        return self._queue.qsize()

    def empty(self) -> bool:
        """True if the queue has no items."""
        return self._queue.empty()

    async def push(self, item: WorkItem) -> None:
        """Enqueue a work item with priority ordering.

        Higher priority values are dispatched first (negated for min-heap).
        """
        entry = (-item.priority, self._seq, item)
        self._seq += 1
        self._total_pushed += 1
        await self._queue.put(entry)

    async def push_batch(self, items: list[WorkItem]) -> None:
        """Enqueue multiple work items in a single call.

        Items are pushed in list order; within the same priority level
        they will be popped in the order they appear in the list.
        """
        for item in items:
            await self.push(item)

    async def pop(self) -> WorkItem:
        """Dequeue the highest-priority item, blocking until one is available."""
        _neg_priority, _seq, item = await self._queue.get()
        self._total_popped += 1
        return item

    async def drain(self) -> list[WorkItem]:
        """Remove and return all items currently in the queue.

        Used for clean shutdown. Does not block — only drains what is
        already enqueued.
        """
        items: list[WorkItem] = []
        while not self._queue.empty():
            try:
                _neg_priority, _seq, item = self._queue.get_nowait()
                self._total_popped += 1
                items.append(item)
            except asyncio.QueueEmpty:
                break
        return items
