"""LLM provider abstraction — base classes, response type, and error hierarchy."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mirrorfish.models import AgentTask, WorkItem


# ---------------------------------------------------------------------------
# Response type (dataclass per MEM015 — high-frequency internal object)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LLMResponse:
    """Structured response from an LLM provider."""

    content: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    raw_response: object = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Error hierarchy
# ---------------------------------------------------------------------------


class ProviderError(Exception):
    """Base exception for all provider-related errors."""

    def __init__(self, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.__cause__ = cause


class RateLimitError(ProviderError):
    """Raised when the provider returns a rate-limit / overloaded response."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        *,
        retry_after: float | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, cause=cause)
        self.retry_after = retry_after


class ProviderTimeoutError(ProviderError):
    """Raised when a provider call exceeds its timeout budget."""

    def __init__(
        self,
        message: str = "Provider request timed out",
        *,
        timeout_seconds: float | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, cause=cause)
        self.timeout_seconds = timeout_seconds


# ---------------------------------------------------------------------------
# Provider ABC
# ---------------------------------------------------------------------------


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def generate(self, task: AgentTask) -> LLMResponse:
        """Generate a completion for the given agent task."""
        ...

    @abstractmethod
    async def count_tokens(self, text: str) -> int:
        """Count tokens in the given text using this provider's tokenizer."""
        ...

    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier used by this provider."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the provider is reachable and operational."""
        ...


# ---------------------------------------------------------------------------
# Result callback type alias
# ---------------------------------------------------------------------------

ResultCallback = Callable[["WorkItem", LLMResponse], Awaitable[None]]
