"""Tests for the engine work queue (GlobalQueue)."""

from __future__ import annotations

import asyncio

import pytest

from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.models import WorkItem


def _make_item(
    id: str = "w1",
    agent_id: str = "agent-1",
    round_number: int = 1,
    task_type: str = "key",
    priority: int = 0,
) -> WorkItem:
    """Helper to create a WorkItem with sensible defaults."""
    return WorkItem(
        id=id,
        agent_id=agent_id,
        round_number=round_number,
        task_type=task_type,
        payload={"prompt": "test"},
        priority=priority,
    )


@pytest.mark.asyncio
async def test_queue_push_pop_single():
    """Push one item, pop returns it."""
    q = GlobalQueue()
    item = _make_item(id="single")
    await q.push(item)

    result = await q.pop()
    assert result.id == "single"
    assert q.empty()


@pytest.mark.asyncio
async def test_queue_priority_ordering():
    """Higher priority items pop first."""
    q = GlobalQueue()
    low = _make_item(id="low", priority=0, task_type="crowd")
    high = _make_item(id="high", priority=1, task_type="key")

    # Push low first, then high
    await q.push(low)
    await q.push(high)

    # High priority pops first regardless of insertion order
    first = await q.pop()
    second = await q.pop()
    assert first.id == "high"
    assert second.id == "low"


@pytest.mark.asyncio
async def test_queue_fifo_same_priority():
    """Same priority items come out in insertion order (FIFO)."""
    q = GlobalQueue()
    items = [_make_item(id=f"item-{i}", priority=5) for i in range(5)]

    for item in items:
        await q.push(item)

    popped = []
    for _ in range(5):
        popped.append(await q.pop())

    assert [it.id for it in popped] == [f"item-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_queue_pop_blocks_until_available():
    """Pop on empty queue blocks, then resolves when item pushed."""
    q = GlobalQueue()
    result: list[WorkItem] = []

    async def delayed_push():
        await asyncio.sleep(0.05)
        await q.push(_make_item(id="delayed"))

    async def blocking_pop():
        item = await q.pop()
        result.append(item)

    # Both run concurrently — pop blocks until push happens
    await asyncio.gather(blocking_pop(), delayed_push())

    assert len(result) == 1
    assert result[0].id == "delayed"


@pytest.mark.asyncio
async def test_queue_push_batch():
    """Batch push makes all items retrievable."""
    q = GlobalQueue()
    items = [_make_item(id=f"batch-{i}") for i in range(4)]

    await q.push_batch(items)

    assert q.size() == 4
    popped = []
    for _ in range(4):
        popped.append(await q.pop())
    assert {it.id for it in popped} == {f"batch-{i}" for i in range(4)}


@pytest.mark.asyncio
async def test_queue_drain():
    """Drain returns all remaining items and empties the queue."""
    q = GlobalQueue()
    items = [_make_item(id=f"drain-{i}", priority=i) for i in range(3)]
    await q.push_batch(items)

    drained = await q.drain()

    assert q.empty()
    assert q.size() == 0
    # Drain should return items in priority order (highest first)
    assert drained[0].id == "drain-2"
    assert drained[1].id == "drain-1"
    assert drained[2].id == "drain-0"


@pytest.mark.asyncio
async def test_queue_metrics():
    """total_pushed and total_popped track correctly."""
    q = GlobalQueue()
    assert q.total_pushed == 0
    assert q.total_popped == 0

    await q.push_batch([_make_item(id=f"m-{i}") for i in range(3)])
    assert q.total_pushed == 3
    assert q.total_popped == 0

    await q.pop()
    assert q.total_popped == 1

    await q.drain()
    assert q.total_popped == 3
    assert q.total_pushed == 3  # unchanged


@pytest.mark.asyncio
async def test_queue_concurrent_pop():
    """Multiple coroutines popping concurrently each get a unique item."""
    q = GlobalQueue()
    num_items = 10
    items = [_make_item(id=f"conc-{i}") for i in range(num_items)]
    await q.push_batch(items)

    results: list[WorkItem] = []
    lock = asyncio.Lock()

    async def worker():
        item = await q.pop()
        async with lock:
            results.append(item)

    # Launch 10 concurrent poppers
    await asyncio.gather(*[worker() for _ in range(num_items)])

    # All items consumed, no duplicates
    assert len(results) == num_items
    ids = [it.id for it in results]
    assert len(set(ids)) == num_items  # all unique
    assert q.empty()
