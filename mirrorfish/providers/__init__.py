"""Providers subpackage — LLM provider abstraction and factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mirrorfish.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ResultCallback,
)
from mirrorfish.providers.mock import MockProvider

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "MockProvider",
    "ProviderError",
    "ProviderTimeoutError",
    "RateLimitError",
    "ResultCallback",
    "get_provider",
]


def get_provider(config: SimulationConfig) -> LLMProvider:
    """Resolve a provider instance from simulation config.

    Supports: 'mock', 'claude', 'openai'.
    Raises ValueError for unknown provider strings.
    """
    provider_name = config.provider.lower()

    if provider_name == "mock":
        return MockProvider()

    if provider_name == "claude":
        from mirrorfish.providers.claude import ClaudeProvider

        return ClaudeProvider(model=config.model)

    if provider_name == "openai":
        from mirrorfish.providers.openai import OpenAIProvider

        return OpenAIProvider(model=config.model)

    raise ValueError(
        f"Unknown provider: {config.provider!r}. "
        f"Supported: 'mock', 'claude', 'openai'"
    )
