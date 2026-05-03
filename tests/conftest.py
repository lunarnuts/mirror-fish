"""Shared pytest fixtures for mirrorfish tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest
from click.testing import CliRunner

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.models import AgentTask, WorkItem
from mirrorfish.providers.base import LLMResponse, ResultCallback
from mirrorfish.providers.mock import MockProvider


@pytest.fixture
def cli_runner():
    """Provide a Click CLI test runner."""
    return CliRunner()


@pytest.fixture
def default_config():
    """Provide a SimulationConfig instance with default values."""
    return SimulationConfig()


@dataclass
class EngineFixture:
    """All components needed for integration testing the engine."""

    queue: GlobalQueue
    pool: WorkerPool
    provider: MockProvider
    config: SimulationConfig
    results: list[tuple[WorkItem, LLMResponse]] = field(default_factory=list)
    completion_order: list[str] = field(default_factory=list)

    async def result_callback(self, wi: WorkItem, resp: LLMResponse) -> None:
        """Collect results and track completion order."""
        self.results.append((wi, resp))
        self.completion_order.append(wi.id)


@pytest.fixture
def engine_fixture():
    """Create the full engine stack for integration tests.

    Returns a factory function that accepts optional overrides for
    max_concurrency and provider latency_ms.
    """

    async def _build(
        max_concurrency: int = 5,
        latency_ms: float = 0.0,
    ) -> EngineFixture:
        config = SimulationConfig(max_concurrency=max_concurrency)
        provider = MockProvider(latency_ms=latency_ms)
        queue = GlobalQueue()

        fixture = EngineFixture(
            queue=queue,
            pool=None,  # type: ignore[arg-type]  # set below
            provider=provider,
            config=config,
        )

        async def task_resolver(item: WorkItem) -> AgentTask:
            """Fresh context per task — unique to each agent_id."""
            return AgentTask(
                work_item=item,
                context=f"context-for-{item.agent_id}-round-{item.round_number}",
                system_prompt=f"You are agent {item.agent_id}.",
            )

        pool = WorkerPool(
            config=config,
            queue=queue,
            provider=provider,
            task_resolver=task_resolver,
            result_callback=fixture.result_callback,
        )
        fixture.pool = pool
        return fixture

    return _build
