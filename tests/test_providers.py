"""Tests for the LLM provider abstraction layer."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentTask, WorkItem
from mirrorfish.providers import (
    LLMProvider,
    LLMResponse,
    MockProvider,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    get_provider,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_work_item() -> WorkItem:
    return WorkItem(
        id="wi-001",
        agent_id="agent-alpha",
        round_number=3,
        task_type="key",
        payload={"topic": "climate"},
        priority=1,
    )


@pytest.fixture
def sample_task(sample_work_item: WorkItem) -> AgentTask:
    return AgentTask(
        work_item=sample_work_item,
        context="What is your opinion on climate change?",
        system_prompt="You are a policy analyst.",
    )


@pytest.fixture
def empty_task() -> AgentTask:
    """Task with empty context and system prompt — boundary test."""
    return AgentTask(
        work_item=WorkItem(
            id="wi-empty",
            agent_id="agent-empty",
            round_number=1,
            task_type="crowd",
            payload={},
        ),
        context="",
        system_prompt="",
    )


# ---------------------------------------------------------------------------
# MockProvider tests
# ---------------------------------------------------------------------------


class TestMockProvider:
    @pytest.mark.asyncio
    async def test_returns_expected_response_format(self, sample_task: AgentTask):
        provider = MockProvider()
        response = await provider.generate(sample_task)

        assert isinstance(response, LLMResponse)
        assert response.model == "mock-v1"
        assert response.input_tokens >= 0
        assert response.output_tokens >= 0
        assert response.latency_ms >= 0
        assert "agent-alpha" in response.content
        assert "3" in response.content  # round_number

    @pytest.mark.asyncio
    async def test_tracks_calls(self, sample_task: AgentTask):
        provider = MockProvider()
        assert len(provider.calls) == 0

        await provider.generate(sample_task)
        await provider.generate(sample_task)

        assert len(provider.calls) == 2
        assert provider.calls[0] is sample_task
        assert provider.calls[1] is sample_task

    @pytest.mark.asyncio
    async def test_simulates_latency(self, sample_task: AgentTask):
        provider = MockProvider(latency_ms=50.0)

        start = asyncio.get_event_loop().time()
        response = await provider.generate(sample_task)
        elapsed = (asyncio.get_event_loop().time() - start) * 1000

        # Should have waited at least ~50ms (allow some tolerance)
        assert elapsed >= 40.0
        assert response.latency_ms >= 50.0

    @pytest.mark.asyncio
    async def test_configurable_response_content(self, sample_task: AgentTask):
        provider = MockProvider(response_content="custom response")
        response = await provider.generate(sample_task)
        assert response.content == "custom response"

    @pytest.mark.asyncio
    async def test_raises_configured_error(self, sample_task: AgentTask):
        error = ProviderError("simulated failure")
        provider = MockProvider(should_raise=error)

        with pytest.raises(ProviderError, match="simulated failure"):
            await provider.generate(sample_task)

        # Call should still be tracked even on error
        assert len(provider.calls) == 1

    @pytest.mark.asyncio
    async def test_count_tokens(self):
        provider = MockProvider()
        count = await provider.count_tokens("hello world foo bar")
        assert count == 4  # word split

    def test_model_name(self):
        provider = MockProvider(model="test-model")
        assert provider.model_name() == "test-model"

    @pytest.mark.asyncio
    async def test_health_check(self):
        provider = MockProvider()
        assert await provider.health_check() is True

    @pytest.mark.asyncio
    async def test_empty_context_still_works(self, empty_task: AgentTask):
        """Provider should handle empty context/system_prompt gracefully."""
        provider = MockProvider()
        response = await provider.generate(empty_task)
        assert isinstance(response, LLMResponse)
        assert response.content  # still produces a response


# ---------------------------------------------------------------------------
# get_provider factory tests
# ---------------------------------------------------------------------------


class TestGetProvider:
    def test_mock_provider(self):
        config = SimulationConfig(provider="mock")
        provider = get_provider(config)
        assert isinstance(provider, MockProvider)

    def test_mock_provider_case_insensitive(self):
        config = SimulationConfig(provider="Mock")
        provider = get_provider(config)
        assert isinstance(provider, MockProvider)

    def test_unknown_provider_raises_value_error(self):
        config = SimulationConfig(provider="unknown_provider")
        with pytest.raises(ValueError, match="Unknown provider.*unknown_provider"):
            get_provider(config)

    def test_claude_provider_creation(self):
        """Verify get_provider('claude') attempts to create a ClaudeProvider."""
        import sys

        # Create a fake anthropic module so the provider can construct
        mock_anthropic = MagicMock()
        mock_anthropic.AsyncAnthropic.return_value = MagicMock()
        mock_anthropic.RateLimitError = type("RateLimitError", (Exception,), {})
        mock_anthropic.APIStatusError = type("APIStatusError", (Exception,), {})
        sys.modules["anthropic"] = mock_anthropic

        try:
            import importlib
            import mirrorfish.providers.claude as claude_mod

            # Reload with fake anthropic available
            importlib.reload(claude_mod)
            assert claude_mod._ANTHROPIC_AVAILABLE is True

            config = SimulationConfig(provider="claude", model="claude-sonnet-4-20250514")
            provider = get_provider(config)
            assert provider.model_name() == "claude-sonnet-4-20250514"
        finally:
            del sys.modules["anthropic"]
            importlib.reload(claude_mod)

    def test_openai_provider_creation(self):
        """Verify get_provider('openai') attempts to create an OpenAIProvider."""
        import sys

        mock_openai = MagicMock()
        mock_openai.AsyncOpenAI.return_value = MagicMock()
        mock_openai.RateLimitError = type("RateLimitError", (Exception,), {})
        mock_openai.APITimeoutError = type("APITimeoutError", (Exception,), {})
        mock_openai.APIStatusError = type("APIStatusError", (Exception,), {})
        sys.modules["openai"] = mock_openai

        try:
            import importlib
            import mirrorfish.providers.openai as openai_mod

            importlib.reload(openai_mod)
            assert openai_mod._OPENAI_AVAILABLE is True

            config = SimulationConfig(provider="openai", model="gpt-4o-mini")
            provider = get_provider(config)
            assert provider.model_name() == "gpt-4o-mini"
        finally:
            del sys.modules["openai"]
            importlib.reload(openai_mod)


# ---------------------------------------------------------------------------
# ClaudeProvider unit tests (mocked SDK)
# ---------------------------------------------------------------------------


class TestClaudeProvider:
    @pytest.mark.asyncio
    async def test_generates_correct_api_call(self, sample_task: AgentTask):
        """Verify ClaudeProvider builds the correct messages API call."""
        import importlib
        import sys

        mock_anthropic = MagicMock()
        mock_anthropic.AsyncAnthropic.return_value = MagicMock()
        mock_anthropic.RateLimitError = type("RateLimitError", (Exception,), {})
        mock_anthropic.APIStatusError = type("APIStatusError", (Exception,), {})
        sys.modules["anthropic"] = mock_anthropic

        try:
            import mirrorfish.providers.claude as claude_mod

            importlib.reload(claude_mod)

            # Create provider with mocked SDK
            mock_client = AsyncMock()
            mock_response = MagicMock()
            mock_response.content = [MagicMock(text="AI response")]
            mock_response.model = "claude-sonnet-4-20250514"
            mock_response.usage.input_tokens = 25
            mock_response.usage.output_tokens = 10
            mock_client.messages.create = AsyncMock(return_value=mock_response)

            provider = claude_mod.ClaudeProvider(model="claude-sonnet-4-20250514")
            provider._client = mock_client

            response = await provider.generate(sample_task)

            mock_client.messages.create.assert_called_once_with(
                model="claude-sonnet-4-20250514",
                max_tokens=8192,
                system="You are a policy analyst.",
                messages=[{"role": "user", "content": "What is your opinion on climate change?"}],
            )
            assert response.content == "AI response"
            assert response.input_tokens == 25
            assert response.output_tokens == 10
        finally:
            del sys.modules["anthropic"]
            importlib.reload(claude_mod)

    def test_raises_on_missing_sdk(self):
        """When anthropic is not installed, constructor raises ProviderError."""
        import importlib

        import mirrorfish.providers.claude as claude_mod

        # Module should already have _ANTHROPIC_AVAILABLE = False
        importlib.reload(claude_mod)
        if claude_mod._ANTHROPIC_AVAILABLE:
            pytest.skip("anthropic SDK is installed in this environment")
        assert claude_mod._ANTHROPIC_AVAILABLE is False
        with pytest.raises(ProviderError, match="anthropic package not installed"):
            claude_mod.ClaudeProvider()


# ---------------------------------------------------------------------------
# OpenAIProvider unit tests (mocked SDK)
# ---------------------------------------------------------------------------


class TestOpenAIProvider:
    @pytest.mark.asyncio
    async def test_generates_correct_api_call(self, sample_task: AgentTask):
        """Verify OpenAIProvider builds the correct chat completions call."""
        import importlib
        import sys

        mock_openai = MagicMock()
        mock_openai.AsyncOpenAI.return_value = MagicMock()
        mock_openai.RateLimitError = type("RateLimitError", (Exception,), {})
        mock_openai.APITimeoutError = type("APITimeoutError", (Exception,), {})
        mock_openai.APIStatusError = type("APIStatusError", (Exception,), {})
        sys.modules["openai"] = mock_openai

        try:
            import mirrorfish.providers.openai as openai_mod

            importlib.reload(openai_mod)

            mock_client = AsyncMock()
            mock_choice = MagicMock()
            mock_choice.message.content = "OpenAI response"
            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            mock_response.model = "gpt-4o-mini"
            mock_response.usage.prompt_tokens = 20
            mock_response.usage.completion_tokens = 8
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

            provider = openai_mod.OpenAIProvider(model="gpt-4o-mini")
            provider._client = mock_client

            response = await provider.generate(sample_task)

            mock_client.chat.completions.create.assert_called_once_with(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a policy analyst."},
                    {"role": "user", "content": "What is your opinion on climate change?"},
                ],
                max_tokens=4096,
            )
            assert response.content == "OpenAI response"
            assert response.input_tokens == 20
            assert response.output_tokens == 8
        finally:
            del sys.modules["openai"]
            importlib.reload(openai_mod)

    def test_raises_on_missing_sdk(self):
        """When openai is not installed, constructor raises ProviderError."""
        import importlib

        import mirrorfish.providers.openai as openai_mod

        importlib.reload(openai_mod)
        if openai_mod._OPENAI_AVAILABLE:
            pytest.skip("openai SDK is installed in this environment")
        assert openai_mod._OPENAI_AVAILABLE is False
        with pytest.raises(ProviderError, match="openai package not installed"):
            openai_mod.OpenAIProvider()


# ---------------------------------------------------------------------------
# Error hierarchy tests
# ---------------------------------------------------------------------------


class TestErrorHierarchy:
    def test_provider_error_is_exception(self):
        assert issubclass(ProviderError, Exception)

    def test_rate_limit_error_is_provider_error(self):
        assert issubclass(RateLimitError, ProviderError)

    def test_timeout_error_is_provider_error(self):
        assert issubclass(ProviderTimeoutError, ProviderError)

    def test_rate_limit_has_retry_after(self):
        err = RateLimitError("too fast", retry_after=5.0)
        assert err.retry_after == 5.0
        assert "too fast" in str(err)

    def test_timeout_has_seconds(self):
        err = ProviderTimeoutError("slow", timeout_seconds=120.0)
        assert err.timeout_seconds == 120.0

    def test_provider_error_preserves_cause(self):
        original = ValueError("bad input")
        err = ProviderError("wrapper", cause=original)
        assert err.__cause__ is original
