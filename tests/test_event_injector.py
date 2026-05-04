"""Unit tests for EventInjector — trigger logic, generation, and failure paths."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from mirrorfish.engine.event_injector import EventInjector
from mirrorfish.models import Opinion, RoundState
from mirrorfish.pipeline.search import MockSearchProvider, SearchResult
from mirrorfish.providers.base import LLMResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_round_state(
    round_number: int, stance_labels: dict[str, str] | None = None
) -> RoundState:
    """Create a RoundState with optional stance_labels."""
    return RoundState(
        round_number=round_number,
        completed_tasks=5,
        total_tasks=5,
        opinions={
            "agent-a": Opinion(position="Agree", confidence=0.8, reasoning="Because"),
            "agent-b": Opinion(position="Disagree", confidence=0.6, reasoning="Because"),
        },
        stance_labels=stance_labels,
    )


@pytest.fixture
def mock_provider() -> AsyncMock:
    """LLMProvider mock that returns a canned event response."""
    provider = AsyncMock()
    provider.generate = AsyncMock(
        return_value=LLMResponse(
            content="Major AI coding platform Cursor reports a 40% error rate in production code generation, affecting millions of developers worldwide.",
            model="test-model",
            input_tokens=100,
            output_tokens=50,
            latency_ms=200.0,
        )
    )
    return provider


@pytest.fixture
def mock_search_provider() -> MockSearchProvider:
    """MockSearchProvider with custom event-relevant results."""
    return MockSearchProvider(
        results=[
            SearchResult(
                query="AI coding",
                title="AI Coding Tools Under Fire",
                url="https://example.com/ai-coding-issues",
                snippet="Reports of increased error rates in AI coding tools.",
                source_name="TechNews",
            ),
            SearchResult(
                query="AI coding",
                title="Developer Productivity Metrics 2026",
                url="https://example.com/dev-productivity",
                snippet="New study shows AI tool reliability varies widely.",
                source_name="DevSurvey",
            ),
        ]
    )


@pytest.fixture
def injector(mock_provider: AsyncMock, mock_search_provider: MockSearchProvider) -> EventInjector:
    """EventInjector with default config: events at round 3, stability_threshold=3."""
    return EventInjector(
        provider=mock_provider,
        search_provider=mock_search_provider,
        event_rounds=[3, 7],
        stability_threshold=3,
    )


# ---------------------------------------------------------------------------
# should_inject — scheduled rounds
# ---------------------------------------------------------------------------


class TestShouldInjectScheduled:
    """Tests for scheduled round triggers."""

    def test_returns_true_for_scheduled_round(self, injector: EventInjector) -> None:
        """should_inject returns True when round_number is in event_rounds."""
        assert injector.should_inject(3, []) is True
        assert injector.should_inject(7, []) is True

    def test_returns_false_for_unscheduled_round(self, injector: EventInjector) -> None:
        """should_inject returns False for rounds not in event_rounds."""
        assert injector.should_inject(1, []) is False
        assert injector.should_inject(5, []) is False


# ---------------------------------------------------------------------------
# should_inject — stability detection
# ---------------------------------------------------------------------------


class TestShouldInjectStability:
    """Tests for stability-based injection triggers."""

    def test_returns_true_when_stability_threshold_met(self, injector: EventInjector) -> None:
        """should_inject returns True when last N rounds have identical labels."""
        same_labels = {"agent-a": "Strongly supports AI regulation", "agent-b": "Opposes AI regulation entirely"}
        round_states = [
            _make_round_state(1, stance_labels=same_labels),
            _make_round_state(2, stance_labels=same_labels),
            _make_round_state(3, stance_labels=same_labels),
        ]
        # Round 4 is not scheduled, but stability triggers
        assert injector.should_inject(4, round_states) is True

    def test_returns_false_when_labels_differ(self, injector: EventInjector) -> None:
        """should_inject returns False when recent labels show drift."""
        round_states = [
            _make_round_state(1, stance_labels={"agent-a": "Supports regulation", "agent-b": "Opposes regulation"}),
            _make_round_state(2, stance_labels={"agent-a": "Supports regulation", "agent-b": "Neutral on regulation"}),
            _make_round_state(3, stance_labels={"agent-a": "Strongly supports regulation", "agent-b": "Neutral on regulation"}),
        ]
        assert injector.should_inject(4, round_states) is False

    def test_returns_false_with_insufficient_history(self, injector: EventInjector) -> None:
        """should_inject returns False when fewer rounds than stability_threshold."""
        same_labels = {"agent-a": "Same label", "agent-b": "Same label"}
        round_states = [
            _make_round_state(1, stance_labels=same_labels),
            _make_round_state(2, stance_labels=same_labels),
        ]
        # Need 3 rounds but only have 2
        assert injector.should_inject(4, round_states) is False

    def test_handles_none_stance_labels_gracefully(self, injector: EventInjector) -> None:
        """should_inject treats None stance_labels as 'no data', not 'stable'."""
        round_states = [
            _make_round_state(1, stance_labels=None),
            _make_round_state(2, stance_labels=None),
            _make_round_state(3, stance_labels=None),
        ]
        # None labels should NOT be treated as stable (identical)
        assert injector.should_inject(4, round_states) is False

    def test_mixed_none_and_real_labels_not_stable(self, injector: EventInjector) -> None:
        """should_inject returns False when some rounds have None labels."""
        labels = {"agent-a": "Same", "agent-b": "Same"}
        round_states = [
            _make_round_state(1, stance_labels=labels),
            _make_round_state(2, stance_labels=None),
            _make_round_state(3, stance_labels=labels),
        ]
        assert injector.should_inject(4, round_states) is False


# ---------------------------------------------------------------------------
# generate_event
# ---------------------------------------------------------------------------


class TestGenerateEvent:
    """Tests for event generation via LLM + search."""

    @pytest.mark.asyncio
    async def test_calls_provider_and_search_formats_with_urls(
        self, injector: EventInjector, mock_provider: AsyncMock, mock_search_provider: MockSearchProvider
    ) -> None:
        """generate_event calls provider, grounds with search, includes URLs."""
        result = await injector.generate_event("AI coding tools impact on development", round_number=3)

        # Provider was called
        mock_provider.generate.assert_called_once()
        call_task = mock_provider.generate.call_args[0][0]
        assert call_task.work_item.agent_id == "event_injector"
        assert call_task.work_item.round_number == 3

        # Result includes event text and source URLs
        assert "Cursor" in result
        assert "https://example.com/ai-coding-issues" in result
        assert "https://example.com/dev-productivity" in result
        assert "Sources:" in result

    @pytest.mark.asyncio
    async def test_returns_empty_string_on_provider_failure(
        self, mock_search_provider: MockSearchProvider
    ) -> None:
        """generate_event returns '' when provider raises an exception."""
        failing_provider = AsyncMock()
        failing_provider.generate = AsyncMock(side_effect=RuntimeError("API timeout"))

        injector = EventInjector(
            provider=failing_provider,
            search_provider=mock_search_provider,
            event_rounds=[3],
            stability_threshold=3,
        )

        result = await injector.generate_event("AI tools", round_number=3)
        assert result == ""

    @pytest.mark.asyncio
    async def test_returns_event_with_ungrounded_note_when_search_empty(
        self, mock_provider: AsyncMock
    ) -> None:
        """generate_event adds ungrounded note when search returns no results."""
        empty_search = MockSearchProvider(results=[])
        injector = EventInjector(
            provider=mock_provider,
            search_provider=empty_search,
            event_rounds=[3],
            stability_threshold=3,
        )

        result = await injector.generate_event("AI tools", round_number=3)
        assert "ungrounded" in result
        assert "Cursor" in result  # Event text still present

    @pytest.mark.asyncio
    async def test_event_text_capped_at_200_words(self) -> None:
        """generate_event truncates LLM output to 200 words max."""
        # Generate a 300-word response
        long_response = " ".join(["word"] * 300)
        provider = AsyncMock()
        provider.generate = AsyncMock(
            return_value=LLMResponse(
                content=long_response,
                model="test",
                input_tokens=100,
                output_tokens=300,
                latency_ms=100.0,
            )
        )
        search = MockSearchProvider(results=[])
        injector = EventInjector(
            provider=provider,
            search_provider=search,
            event_rounds=[3],
            stability_threshold=3,
        )

        result = await injector.generate_event("topic", round_number=3)
        # The event text part (before the ungrounded note) should be ≤200 words
        event_line = result.split("\n\n")[0]
        assert len(event_line.split()) <= 200


# ---------------------------------------------------------------------------
# maybe_inject — orchestration
# ---------------------------------------------------------------------------


class TestMaybeInject:
    """Tests for the maybe_inject orchestration method."""

    @pytest.mark.asyncio
    async def test_returns_event_when_should_inject_true(
        self, injector: EventInjector
    ) -> None:
        """maybe_inject returns event text when injection is triggered."""
        result = await injector.maybe_inject(
            round_number=3,  # Scheduled round
            round_states=[],
            topic="AI coding tools",
        )
        assert result != ""
        assert "Cursor" in result

    @pytest.mark.asyncio
    async def test_returns_empty_when_should_inject_false(
        self, injector: EventInjector
    ) -> None:
        """maybe_inject returns '' when no trigger condition is met."""
        result = await injector.maybe_inject(
            round_number=5,  # Not scheduled, no stability trigger
            round_states=[],
            topic="AI coding tools",
        )
        assert result == ""

    @pytest.mark.asyncio
    async def test_orchestrates_stability_trigger(
        self, injector: EventInjector
    ) -> None:
        """maybe_inject fires on stability trigger (not just scheduled rounds)."""
        same_labels = {"agent-a": "Identical stance", "agent-b": "Identical stance"}
        round_states = [
            _make_round_state(1, stance_labels=same_labels),
            _make_round_state(2, stance_labels=same_labels),
            _make_round_state(3, stance_labels=same_labels),
        ]
        result = await injector.maybe_inject(
            round_number=4,  # Not scheduled, but stable
            round_states=round_states,
            topic="AI coding tools",
        )
        assert result != ""
