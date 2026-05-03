"""Tests for the engine: GlobalQueue, Worker, and WorkerPool."""

from __future__ import annotations

import asyncio

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.pool import PoolStats, WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.worker import Worker
from mirrorfish.models import AgentTask, WorkItem
from mirrorfish.providers.base import LLMResponse, ProviderError, ResultCallback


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


# ===========================================================================
# Worker tests
# ===========================================================================


class FakeProvider:
    """Minimal LLMProvider for testing — returns canned responses."""

    def __init__(self, *, fail_on: set[str] | None = None) -> None:
        self._fail_on = fail_on or set()
        self.calls: list[AgentTask] = []

    async def generate(self, task: AgentTask) -> LLMResponse:
        self.calls.append(task)
        if task.work_item.id in self._fail_on:
            raise ProviderError(f"Simulated failure for {task.work_item.id}")
        return LLMResponse(
            content=f"response-{task.work_item.id}",
            model="fake",
            input_tokens=10,
            output_tokens=5,
            latency_ms=1.0,
        )

    async def count_tokens(self, text: str) -> int:
        return len(text.split())

    def model_name(self) -> str:
        return "fake-model"

    async def health_check(self) -> bool:
        return True


async def _simple_resolver(item: WorkItem) -> AgentTask:
    """Resolve a WorkItem into a minimal AgentTask."""
    return AgentTask(
        work_item=item,
        context="test-context",
        system_prompt="You are a test agent.",
    )


@pytest.mark.asyncio
async def test_worker_processes_single_task():
    """Worker pops a task, resolves it, calls provider, invokes callback."""
    q = GlobalQueue()
    item = _make_item(id="w-single")
    await q.push(item)

    provider = FakeProvider()
    results: list[tuple[WorkItem, LLMResponse]] = []

    async def callback(wi: WorkItem, resp: LLMResponse) -> None:
        results.append((wi, resp))

    worker = Worker(
        worker_id="test-w1",
        queue=q,
        provider=provider,
        task_resolver=_simple_resolver,
        result_callback=callback,
    )

    # Run worker briefly then stop
    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.05)
    await worker.stop()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    assert len(results) == 1
    assert results[0][0].id == "w-single"
    assert results[0][1].content == "response-w-single"
    assert worker.tasks_completed == 1
    assert worker.tasks_failed == 0


@pytest.mark.asyncio
async def test_worker_no_state_between_tasks():
    """Worker resolves each task independently — no carryover between iterations."""
    q = GlobalQueue()
    await q.push(_make_item(id="task-a"))
    await q.push(_make_item(id="task-b"))

    provider = FakeProvider()
    resolver_calls: list[str] = []

    async def tracking_resolver(item: WorkItem) -> AgentTask:
        resolver_calls.append(item.id)
        return await _simple_resolver(item)

    results: list[tuple[WorkItem, LLMResponse]] = []

    async def callback(wi: WorkItem, resp: LLMResponse) -> None:
        results.append((wi, resp))

    worker = Worker(
        worker_id="test-w2",
        queue=q,
        provider=provider,
        task_resolver=tracking_resolver,
        result_callback=callback,
    )

    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.1)
    await worker.stop()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    # Both tasks resolved independently
    assert resolver_calls == ["task-a", "task-b"]
    assert len(results) == 2
    assert worker.tasks_completed == 2


@pytest.mark.asyncio
async def test_worker_handles_provider_error():
    """Worker continues processing after a ProviderError — no crash-loop."""
    q = GlobalQueue()
    await q.push(_make_item(id="fail-item"))
    await q.push(_make_item(id="pass-item"))

    provider = FakeProvider(fail_on={"fail-item"})
    results: list[tuple[WorkItem, LLMResponse]] = []

    async def callback(wi: WorkItem, resp: LLMResponse) -> None:
        results.append((wi, resp))

    worker = Worker(
        worker_id="test-w3",
        queue=q,
        provider=provider,
        task_resolver=_simple_resolver,
        result_callback=callback,
    )

    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.1)
    await worker.stop()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    # First task failed, second succeeded
    assert worker.tasks_failed == 1
    assert worker.tasks_completed == 1
    assert len(results) == 1
    assert results[0][0].id == "pass-item"


# ===========================================================================
# WorkerPool tests
# ===========================================================================


@pytest.mark.asyncio
async def test_pool_starts_n_workers():
    """Pool starts the configured number of workers, all running."""
    q = GlobalQueue()
    provider = FakeProvider()
    config = SimulationConfig(max_concurrency=3)

    pool = WorkerPool(
        config=config,
        queue=q,
        provider=provider,
        task_resolver=_simple_resolver,
        result_callback=_noop_callback,
    )

    await pool.start()
    await asyncio.sleep(0.05)  # let workers spin up

    assert pool.active_workers == 3

    await pool.stop()


@pytest.mark.asyncio
async def test_pool_stops_cleanly():
    """Pool stop cancels all worker tasks — no dangling asyncio tasks."""
    q = GlobalQueue()
    provider = FakeProvider()
    config = SimulationConfig(max_concurrency=3)

    pool = WorkerPool(
        config=config,
        queue=q,
        provider=provider,
        task_resolver=_simple_resolver,
        result_callback=_noop_callback,
    )

    await pool.start()
    await asyncio.sleep(0.05)
    assert pool.active_workers == 3

    await pool.stop()

    # After stop, all workers should be inactive and lists cleared
    assert pool.active_workers == 0


@pytest.mark.asyncio
async def test_pool_scale_up_down():
    """Pool can scale from 3 to 5 workers, then down to 2."""
    q = GlobalQueue()
    provider = FakeProvider()
    config = SimulationConfig(max_concurrency=3)

    pool = WorkerPool(
        config=config,
        queue=q,
        provider=provider,
        task_resolver=_simple_resolver,
        result_callback=_noop_callback,
    )

    await pool.start()
    await asyncio.sleep(0.05)
    assert pool.active_workers == 3

    # Scale up
    await pool.scale(5)
    await asyncio.sleep(0.05)
    assert pool.active_workers == 5

    # Scale down
    await pool.scale(2)
    await asyncio.sleep(0.05)
    assert pool.active_workers == 2

    await pool.stop()


@pytest.mark.asyncio
async def test_pool_stats():
    """PoolStats reflects completed and failed counts from workers."""
    q = GlobalQueue()
    await q.push(_make_item(id="ok-1"))
    await q.push(_make_item(id="fail-1"))
    await q.push(_make_item(id="ok-2"))

    provider = FakeProvider(fail_on={"fail-1"})
    config = SimulationConfig(max_concurrency=2)

    results: list[tuple[WorkItem, LLMResponse]] = []

    async def callback(wi: WorkItem, resp: LLMResponse) -> None:
        results.append((wi, resp))

    pool = WorkerPool(
        config=config,
        queue=q,
        provider=provider,
        task_resolver=_simple_resolver,
        result_callback=callback,
    )

    await pool.start()
    # Wait for all 3 items to be processed
    await asyncio.sleep(0.2)
    await pool.stop()

    stats = pool.stats
    assert stats.total_completed == 2
    assert stats.total_failed == 1
    assert stats.queue_depth == 0


async def _noop_callback(wi: WorkItem, resp: LLMResponse) -> None:
    """No-op result callback for tests that don't need result inspection."""
    pass
