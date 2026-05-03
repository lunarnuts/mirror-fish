"""OpenAI LLM provider with retry and timeout handling."""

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
    import openai

    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 120.0
_MAX_RETRIES = 3
_BASE_DELAY = 1.0


class OpenAIProvider(LLMProvider):
    """OpenAI provider with exponential backoff retry on 429 / server errors."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = _MAX_RETRIES,
    ) -> None:
        if not _OPENAI_AVAILABLE:
            raise ProviderError(
                "openai package not installed. Install with: pip install openai"
            )
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries
        self._client: Any = openai.AsyncOpenAI(
            api_key=api_key, timeout=timeout
        )

    async def generate(self, task: AgentTask) -> LLMResponse:
        """Call OpenAI chat completions API with retry on rate limits."""
        last_error: BaseException | None = None

        for attempt in range(self._max_retries + 1):
            try:
                start = time.perf_counter()
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": task.system_prompt},
                        {"role": "user", "content": task.context},
                    ],
                    max_tokens=4096,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0

                content = ""
                if response.choices:
                    content = response.choices[0].message.content or ""

                usage = response.usage
                input_tokens = usage.prompt_tokens if usage else 0
                output_tokens = usage.completion_tokens if usage else 0

                return LLMResponse(
                    content=content,
                    model=response.model or self._model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=elapsed_ms,
                    raw_response=response,
                )

            except openai.RateLimitError as exc:
                last_error = exc
                # Check for Retry-After header
                retry_after_header = getattr(exc, "headers", {}) or {}
                retry_after = float(
                    retry_after_header.get("retry-after", _BASE_DELAY * (2**attempt))
                )
                logger.warning(
                    "OpenAI rate limit (attempt %d/%d), retrying in %.1fs",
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

            except openai.APITimeoutError as exc:
                raise ProviderTimeoutError(
                    f"OpenAI request timed out after {self._timeout}s",
                    timeout_seconds=self._timeout,
                    cause=exc,
                ) from exc

            except openai.APIStatusError as exc:
                if exc.status_code in (500, 502, 503):
                    last_error = exc
                    retry_after = _BASE_DELAY * (2**attempt)
                    logger.warning(
                        "OpenAI server error %d (attempt %d/%d), retrying in %.1fs",
                        exc.status_code,
                        attempt + 1,
                        self._max_retries + 1,
                        retry_after,
                    )
                    if attempt < self._max_retries:
                        await asyncio.sleep(retry_after)
                    else:
                        raise ProviderError(
                            f"OpenAI server error after {self._max_retries + 1} attempts",
                            cause=exc,
                        ) from exc
                else:
                    raise ProviderError(
                        f"OpenAI API error: {exc.status_code} {exc.message}",
                        cause=exc,
                    ) from exc

            except (asyncio.TimeoutError, TimeoutError) as exc:
                raise ProviderTimeoutError(
                    f"OpenAI request timed out after {self._timeout}s",
                    timeout_seconds=self._timeout,
                    cause=exc,
                ) from exc

            except Exception as exc:
                raise ProviderError(
                    f"Unexpected OpenAI error: {exc}",
                    cause=exc,
                ) from exc

        raise ProviderError("Max retries exhausted", cause=last_error)  # pragma: no cover

    async def count_tokens(self, text: str) -> int:
        """Rough token estimate (OpenAI ~4 chars per token)."""
        # tiktoken would be more accurate but adds a heavy dependency
        return len(text) // 4

    def model_name(self) -> str:
        return self._model

    async def health_check(self) -> bool:
        """Quick verification of API connectivity."""
        try:
            await self._client.models.list()
            return True
        except Exception:
            return False
