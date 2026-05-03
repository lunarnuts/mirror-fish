"""Tests for SlidingWindow memory compression."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from mirrorfish.memory.schemas import AgentMemory, RoundMemory, estimate_tokens
from mirrorfish.memory.sliding_window import SlidingWindow
from mirrorfish.models import Opinion


def _make_round(
    round_num: int,
    agent_id: str = "agent_1",
    position: str = "agree",
    confidence: float = 0.8,
    raw_context: str = "Some context for this round.",
    interactions: list[str] | None = None,
    state_changes: dict | None = None,
) -> RoundMemory:
    """Helper to create a RoundMemory with defaults."""
    return RoundMemory(
        agent_id=agent_id,
        round_number=round_num,
        opinion=Opinion(
            position=position,
            confidence=confidence,
            reasoning=f"Reasoning for round {round_num}",
        ),
        interactions=interactions or [f"talked to agent_{round_num % 3}"],
        state_changes=state_changes or {},
        raw_context=raw_context,
    )


class TestGetWindow:
    """Tests for SlidingWindow.get_window."""

    def test_get_window_returns_last_n_rounds(self) -> None:
        """10 rounds with window_size=5 → raw has rounds 6-10."""
        sw = SlidingWindow(window_size=5, token_budget=8000)
        rounds = [_make_round(i) for i in range(1, 11)]

        result = sw.get_window(rounds)

        assert len(result.rounds) == 5
        round_numbers = [r.round_number for r in result.rounds]
        assert round_numbers == [6, 7, 8, 9, 10]

    def test_get_window_with_fewer_rounds_than_window(self) -> None:
        """3 rounds with window_size=5 → all raw, no summary."""
        sw = SlidingWindow(window_size=5, token_budget=8000)
        rounds = [_make_round(i) for i in range(1, 4)]

        result = sw.get_window(rounds)

        assert len(result.rounds) == 3
        assert result.summary == ""
        round_numbers = [r.round_number for r in result.rounds]
        assert round_numbers == [1, 2, 3]

    def test_get_window_empty_rounds(self) -> None:
        """Empty rounds list returns empty AgentMemory with token_count=0."""
        sw = SlidingWindow(window_size=5, token_budget=4000)

        result = sw.get_window([])

        assert result.rounds == []
        assert result.summary == ""
        assert result.token_count == 0
        assert result.total_rounds_seen == 0

    def test_single_round_exceeding_budget_truncated(self) -> None:
        """Single round with content exceeding budget gets truncated gracefully."""
        sw = SlidingWindow(window_size=5, token_budget=50)
        # Create a round with very large raw_context (200 tokens = 800 chars)
        big_context = "x" * 800
        rounds = [_make_round(1, raw_context=big_context)]

        # Should not crash
        result = sw.get_window(rounds)

        # Token count should be within budget after truncation
        assert result.token_count <= sw.token_budget
        assert result.total_rounds_seen == 1


class TestNeedsCompression:
    """Tests for SlidingWindow.needs_compression."""

    def test_needs_compression_true(self) -> None:
        """total_rounds > window_size → True."""
        sw = SlidingWindow(window_size=5)
        assert sw.needs_compression(6) is True
        assert sw.needs_compression(100) is True

    def test_needs_compression_false(self) -> None:
        """total_rounds <= window_size → False."""
        sw = SlidingWindow(window_size=5)
        assert sw.needs_compression(5) is False
        assert sw.needs_compression(3) is False
        assert sw.needs_compression(0) is False


class TestSummarizeOld:
    """Tests for SlidingWindow.summarize_old."""

    def test_summarize_old_extracts_opinion_evolution(self) -> None:
        """Summary contains position changes from first to last round."""
        sw = SlidingWindow(window_size=5, token_budget=4000)
        rounds = [
            _make_round(1, position="agree", confidence=0.6),
            _make_round(2, position="neutral", confidence=0.5),
            _make_round(3, position="disagree", confidence=0.9),
        ]

        summary = sw.summarize_old(rounds)

        assert "agree" in summary
        assert "disagree" in summary
        # Should show evolution from first to last
        assert "0.6" in summary
        assert "0.9" in summary

    def test_summarize_old_respects_budget(self) -> None:
        """Large input produces summary within the summary_budget allocation."""
        sw = SlidingWindow(window_size=5, token_budget=200)
        # Create many rounds with lots of interactions to generate big summary
        rounds = [
            _make_round(
                i,
                interactions=[f"interaction_{i}_{j}" for j in range(20)],
                state_changes={f"key_{i}_{j}": f"val_{j}" for j in range(10)},
            )
            for i in range(1, 30)
        ]

        summary = sw.summarize_old(rounds)

        # summary_budget = 40% of 200 = 80 tokens
        assert estimate_tokens(summary) <= sw.summary_budget

    def test_custom_summarizer_called(self) -> None:
        """Custom summarizer is invoked instead of rule-based logic."""
        sw = SlidingWindow(window_size=5, token_budget=4000)
        rounds = [_make_round(i) for i in range(1, 6)]

        mock_summarizer = MagicMock(return_value="Custom summary output")
        result = sw.summarize_old(rounds, summarizer=mock_summarizer)

        mock_summarizer.assert_called_once_with(rounds, None)
        assert result == "Custom summary output"


class TestTokenBudget:
    """Tests for token budget enforcement."""

    def test_token_budget_enforced(self) -> None:
        """40 rounds of data, AgentMemory.token_count <= token_budget."""
        sw = SlidingWindow(window_size=5, token_budget=4000)
        rounds = [
            _make_round(
                i,
                raw_context=f"Detailed context for round {i} " * 10,
                interactions=[f"talked to agent_{j}" for j in range(5)],
                state_changes={"mood": f"state_{i}", "energy": i * 10},
            )
            for i in range(1, 41)
        ]

        result = sw.get_window(rounds)

        assert result.token_count <= sw.token_budget
        assert result.total_rounds_seen == 40
        assert len(result.rounds) == 5
        # Should have a summary for old rounds
        assert result.summary != "" or result.token_count == 0
