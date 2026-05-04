"""Claude (Anthropic) LLM provider with retry and timeout handling."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

from mirrorfish.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
)

if TYPE_CHECKING:
    from mirrorfish.models import AgentTask

try:
    import anthropic

    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 120.0
_MAX_RETRIES = 3
_BASE_DELAY = 1.0  # seconds


class ClaudeProvider(LLMProvider):
    """Anthropic Claude provider with exponential backoff retry."""

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = _MAX_RETRIES,
    ) -> None:
        if not _ANTHROPIC_AVAILABLE:
            raise ProviderError(
                "anthropic package not installed. Install with: pip install anthropic"
            )
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries
        self._client: Any = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout
        )

    async def generate(self, task: AgentTask) -> LLMResponse:
        """Call Claude messages API with retry on overloaded/rate-limit errors."""
        last_error: BaseException | None = None

        for attempt in range(self._max_retries + 1):
            try:
                start = time.perf_counter()
                response = await self._client.messages.create(
                    model=self._model,
                    max_tokens=8192,
                    system=task.system_prompt,
                    messages=[{"role": "user", "content": task.context}],
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0

                content = ""
                if response.content:
                    content = response.content[0].text if response.content else ""

                return LLMResponse(
                    content=content,
                    model=response.model,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    latency_ms=elapsed_ms,
                    raw_response=response,
                )

            except anthropic.RateLimitError as exc:
                last_error = exc
                retry_after = _BASE_DELAY * (2**attempt)
                logger.warning(
                    "Claude rate limit (attempt %d/%d), retrying in %.1fs",
                    attempt + 1,
                    self._max_retries + 1,
                    retry_after,
                )
                if attempt < self._max_retries:
                    await asyncio.sleep(retry_after)
                else:
                    raise RateLimitError(
                        f"Rate limit after {self._max_retries + 1} attempts",
                        retry_after=retry_after,
                        cause=exc,
                    ) from exc

            except anthropic.APIStatusError as exc:
                if exc.status_code == 529:  # overloaded
                    last_error = exc
                    retry_after = _BASE_DELAY * (2**attempt)
                    logger.warning(
                        "Claude overloaded (attempt %d/%d), retrying in %.1fs",
                        attempt + 1,
                        self._max_retries + 1,
                        retry_after,
                    )
                    if attempt < self._max_retries:
                        await asyncio.sleep(retry_after)
                    else:
                        raise ProviderError(
                            f"Claude overloaded after {self._max_retries + 1} attempts",
                            cause=exc,
                        ) from exc
                else:
                    raise ProviderError(
                        f"Claude API error: {exc.status_code} {exc.message}",
                        cause=exc,
                    ) from exc

            except (asyncio.TimeoutError, TimeoutError) as exc:
                raise ProviderTimeoutError(
                    f"Claude request timed out after {self._timeout}s",
                    timeout_seconds=self._timeout,
                    cause=exc,
                ) from exc

            except Exception as exc:
                raise ProviderError(
                    f"Unexpected Claude error: {exc}",
                    cause=exc,
                ) from exc

        # Should not reach here, but safety fallback
        raise ProviderError("Max retries exhausted", cause=last_error)  # pragma: no cover

    async def count_tokens(self, text: str) -> int:
        """Estimate tokens via the messages API count endpoint."""
        try:
            result = await self._client.messages.count_tokens(
                model=self._model,
                messages=[{"role": "user", "content": text}],
            )
            return result.input_tokens
        except Exception:
            # Fallback: rough estimate (4 chars per token)
            return len(text) // 4

    def model_name(self) -> str:
        return self._model

    async def health_check(self) -> bool:
        """Quick ping to verify API connectivity."""
        try:
            await self._client.messages.create(
                model=self._model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ping"}],
            )
            return True
        except Exception:
            return False
