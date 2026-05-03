"""Mock LLM provider for deterministic testing."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from mirrorfish.providers.base import LLMProvider, LLMResponse, ProviderError

if TYPE_CHECKING:
    from mirrorfish.models import AgentTask


class MockProvider(LLMProvider):
    """Deterministic provider that echoes task metadata for test assertions.

    Configurable:
      - response_content: static string or None (defaults to echo mode)
      - latency_ms: simulated async delay per call
      - should_raise: if set, raise this exception on every generate() call
    """

    def __init__(
        self,
        *,
        response_content: str | None = None,
        latency_ms: float = 0.0,
        should_raise: Exception | None = None,
        model: str = "mock-v1",
    ) -> None:
        self._response_content = response_content
        self._latency_ms = latency_ms
        self._should_raise = should_raise
        self._model = model
        self.calls: list[AgentTask] = []

    async def generate(self, task: AgentTask) -> LLMResponse:
        """Return a deterministic response, optionally after simulated latency."""
        self.calls.append(task)

        if self._should_raise is not None:
            raise self._should_raise

        # Simulate latency
        if self._latency_ms > 0:
            await asyncio.sleep(self._latency_ms / 1000.0)

        start = time.perf_counter()
        content = self._response_content or (
            f"mock_response:agent={task.work_item.agent_id},round={task.work_item.round_number}"
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0 + self._latency_ms

        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=len(task.context.split()),
            output_tokens=len(content.split()),
            latency_ms=elapsed_ms,
            raw_response=None,
        )

    async def count_tokens(self, text: str) -> int:
        """Approximate token count (word split) for testing."""
        return len(text.split())

    def model_name(self) -> str:
        return self._model

    async def health_check(self) -> bool:
        return True
