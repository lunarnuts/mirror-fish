"""Unit tests for mirrorfish.engine.confidence — ConfidenceTracker delta rules."""

from __future__ import annotations

import pytest

from mirrorfish.engine.confidence import (
    ADOPTION_BONUS,
    CHALLENGE_PENALTY,
    UNCHALLENGED_BONUS,
    UNCHALLENGED_THRESHOLD,
    ConfidenceDelta,
    ConfidenceTracker,
    _normalize_for_comparison,
    _positions_align,
    _positions_diverge,
)
from mirrorfish.models import Opinion, RoundState


# ---------------------------------------------------------------------------
# Helpers to build test fixtures
# ---------------------------------------------------------------------------


def _opinion(position: str, confidence: float = 0.7) -> Opinion:
    return Opinion(position=position, confidence=confidence, reasoning="test")


def _round_state(
    round_number: int,
    opinions: dict[str, Opinion],
    convergence_score: float | None = None,
) -> RoundState:
    return RoundState(
        round_number=round_number,
        completed_tasks=len(opinions),
        total_tasks=len(opinions),
        opinions=opinions,
        convergence_score=convergence_score,
    )


# ---------------------------------------------------------------------------
# Position comparison tests
# ---------------------------------------------------------------------------


class TestPositionComparison:
    def test_normalize_strips_and_lowercases(self):
        assert _normalize_for_comparison("  Hello World  ") == "hello world"

    def test_diverge_different_positions(self):
        assert _positions_diverge("cats are best", "dogs are best") is True

    def test_diverge_same_positions(self):
        assert _positions_diverge("cats are best", "Cats Are Best") is False

    def test_align_matching(self):
        assert _positions_align("same position", "  Same Position  ") is True

    def test_align_different(self):
        assert _positions_align("position A", "position B") is False


# ---------------------------------------------------------------------------
# Challenge detection tests
# ---------------------------------------------------------------------------


class TestChallengeDetection:
    def setup_method(self):
        self.tracker = ConfidenceTracker()

    def test_basic_challenge_decreases_confidence(self):
        """Agent B lists A in influences + diverges → A gets penalty."""
        state = _round_state(
            0,
            {
                "agent_a": _opinion("cats are best"),
                "agent_b": _opinion("dogs are best"),
            },
        )
        influences = [{"agent_b": ["agent_a"]}]

        deltas = self.tracker.compute_deltas([state], influences, current_round=0)

        assert "agent_a" in deltas
        assert deltas["agent_a"].delta == CHALLENGE_PENALTY
        assert "challenged" in deltas["agent_a"].reason

    def test_no_challenge_when_positions_align(self):
        """Agent B lists A in influences but agrees → no challenge."""
        state = _round_state(
            0,
            {
                "agent_a": _opinion("cats are best"),
                "agent_b": _opinion("Cats Are Best"),
            },
        )
        influences = [{"agent_b": ["agent_a"]}]

        deltas = self.tracker.compute_deltas([state], influences, current_round=0)

        # No delta for agent_a because positions align
        assert "agent_a" not in deltas

    def test_multiple_challenges_stack(self):
        """Multiple challengers each add a penalty."""
        state = _round_state(
            0,
            {
                "agent_a": _opinion("cats"),
                "agent_b": _opinion("dogs"),
                "agent_c": _opinion("birds"),
            },
        )
        influences = [{"agent_b": ["agent_a"], "agent_c": ["agent_a"]}]

        deltas = self.tracker.compute_deltas([state], influences, current_round=0)

        assert "agent_a" in deltas
        assert deltas["agent_a"].delta == pytest.approx(CHALLENGE_PENALTY * 2)
        assert "2x" in deltas["agent_a"].reason


# ---------------------------------------------------------------------------
# Unchallenged detection tests
# ---------------------------------------------------------------------------


class TestUnchallengedDetection:
    def setup_method(self):
        self.tracker = ConfidenceTracker()

    def test_unchallenged_three_rounds_gives_bonus(self):
        """Agent unchallenged for 3 rounds gets the unchallenged bonus."""
        # Build 3 rounds where agent_a is never challenged
        states = []
        influences = []
        for r in range(3):
            states.append(
                _round_state(
                    r,
                    {
                        "agent_a": _opinion("cats"),
                        "agent_b": _opinion("dogs"),
                    },
                )
            )
            # No one lists agent_a in their influences
            influences.append({"agent_b": []})

        deltas = self.tracker.compute_deltas(states, influences, current_round=2)

        assert "agent_a" in deltas
        assert deltas["agent_a"].delta == pytest.approx(UNCHALLENGED_BONUS)
        assert "unchallenged" in deltas["agent_a"].reason

    def test_no_bonus_if_challenged_within_window(self):
        """Agent challenged in round 1 doesn't get unchallenged bonus in round 2."""
        states = [
            _round_state(0, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
            _round_state(1, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
            _round_state(2, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
        ]
        # Round 1: agent_b challenges agent_a
        influences = [
            {},
            {"agent_b": ["agent_a"]},
            {},
        ]

        deltas = self.tracker.compute_deltas(states, influences, current_round=2)

        # agent_a should NOT get unchallenged bonus — only 1 round since last challenge
        assert "agent_a" not in deltas or "unchallenged" not in deltas.get("agent_a", ConfidenceDelta("", 0, "")).reason

    def test_unchallenged_needs_exactly_threshold_rounds(self):
        """Agent needs exactly UNCHALLENGED_THRESHOLD rounds without challenge."""
        # Only 2 rounds — one short of threshold
        states = [
            _round_state(0, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
            _round_state(1, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
        ]
        influences = [{}, {}]

        deltas = self.tracker.compute_deltas(states, influences, current_round=1)

        # 2 rounds unchallenged < threshold of 3 — no bonus
        assert "agent_a" not in deltas or "unchallenged" not in deltas.get("agent_a", ConfidenceDelta("", 0, "")).reason


# ---------------------------------------------------------------------------
# Adoption detection tests
# ---------------------------------------------------------------------------


class TestAdoptionDetection:
    def setup_method(self):
        self.tracker = ConfidenceTracker()

    def test_basic_adoption_gives_bonus(self):
        """Agent B moves to A's position and cites A → A gets adoption bonus."""
        states = [
            _round_state(
                0,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("dogs"),
                },
            ),
            _round_state(
                1,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("cats"),  # B adopts A's position
                },
            ),
        ]
        # Round 1: B cites A as influence
        influences = [{}, {"agent_b": ["agent_a"]}]

        deltas = self.tracker.compute_deltas(states, influences, current_round=1)

        assert "agent_a" in deltas
        assert deltas["agent_a"].delta == pytest.approx(ADOPTION_BONUS)
        assert "adopted" in deltas["agent_a"].reason

    def test_adoption_capped_at_max(self):
        """Multiple adoptions in one round still cap at ADOPTION_BONUS."""
        states = [
            _round_state(
                0,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("dogs"),
                    "agent_c": _opinion("birds"),
                },
            ),
            _round_state(
                1,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("cats"),  # B adopts A
                    "agent_c": _opinion("cats"),  # C adopts A
                },
            ),
        ]
        influences = [{}, {"agent_b": ["agent_a"], "agent_c": ["agent_a"]}]

        deltas = self.tracker.compute_deltas(states, influences, current_round=1)

        assert "agent_a" in deltas
        # Capped at ADOPTION_BONUS even though two agents adopted
        assert deltas["agent_a"].delta == pytest.approx(ADOPTION_BONUS)

    def test_no_adoption_if_already_aligned(self):
        """No adoption bonus if positions were already aligned in previous round."""
        states = [
            _round_state(
                0,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("cats"),  # Already aligned
                },
            ),
            _round_state(
                1,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("cats"),
                },
            ),
        ]
        influences = [{}, {"agent_b": ["agent_a"]}]

        deltas = self.tracker.compute_deltas(states, influences, current_round=1)

        # No adoption — they were already aligned
        assert "agent_a" not in deltas

    def test_no_adoption_on_first_round(self):
        """Cannot detect adoption on round 0 (no previous round to compare)."""
        states = [
            _round_state(0, {"agent_a": _opinion("cats"), "agent_b": _opinion("cats")}),
        ]
        influences = [{"agent_b": ["agent_a"]}]

        deltas = self.tracker.compute_deltas(states, influences, current_round=0)

        # No adoption possible on round 0
        assert "agent_a" not in deltas or "adopted" not in deltas.get("agent_a", ConfidenceDelta("", 0, "")).reason


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def setup_method(self):
        self.tracker = ConfidenceTracker()

    def test_empty_round_states_returns_empty(self):
        """Empty history produces no deltas."""
        assert self.tracker.compute_deltas([], [], current_round=0) == {}

    def test_single_round_no_influences(self):
        """Single round with no influences → no deltas."""
        states = [
            _round_state(0, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
        ]
        deltas = self.tracker.compute_deltas(states, [{}], current_round=0)
        assert deltas == {}

    def test_unknown_agent_id_in_influences_silently_skipped(self):
        """Unknown agent IDs in influence lists don't cause errors."""
        states = [
            _round_state(0, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
        ]
        # agent_x doesn't exist in opinions
        influences = [{"agent_b": ["agent_x", "agent_a"]}]

        # Should not raise — agent_x is simply ignored
        deltas = self.tracker.compute_deltas(states, influences, current_round=0)

        # agent_a still gets challenged by agent_b (divergent positions)
        assert "agent_a" in deltas
        assert deltas["agent_a"].delta == pytest.approx(CHALLENGE_PENALTY)

    def test_negative_current_round_returns_empty(self):
        """Negative round number is handled gracefully."""
        states = [_round_state(0, {"a": _opinion("x")})]
        assert self.tracker.compute_deltas(states, [{}], current_round=-1) == {}

    def test_current_round_not_in_states_returns_empty(self):
        """If current_round doesn't match any RoundState, return empty."""
        states = [_round_state(0, {"a": _opinion("x")})]
        assert self.tracker.compute_deltas(states, [{}], current_round=5) == {}


# ---------------------------------------------------------------------------
# Combined event tests
# ---------------------------------------------------------------------------


class TestCombinedEvents:
    def setup_method(self):
        self.tracker = ConfidenceTracker()

    def test_challenge_and_adoption_combine(self):
        """An agent can be both challenged and have its position adopted."""
        states = [
            _round_state(
                0,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("dogs"),
                    "agent_c": _opinion("birds"),
                },
            ),
            _round_state(
                1,
                {
                    "agent_a": _opinion("cats"),
                    "agent_b": _opinion("fish"),  # Still diverges (challenge)
                    "agent_c": _opinion("cats"),  # Adopts A's position
                },
            ),
        ]
        influences = [
            {},
            {
                "agent_b": ["agent_a"],  # B challenges A (diverges)
                "agent_c": ["agent_a"],  # C adopts A (now aligned, wasn't before)
            },
        ]

        deltas = self.tracker.compute_deltas(states, influences, current_round=1)

        assert "agent_a" in deltas
        expected = CHALLENGE_PENALTY + ADOPTION_BONUS  # -0.05 + 0.05 = 0.0
        assert deltas["agent_a"].delta == pytest.approx(expected)

    def test_unchallenged_plus_adoption(self):
        """Agent gets both unchallenged bonus and adoption bonus."""
        # Build 3 rounds where agent_a is never challenged, then gets adopted in round 3
        states = [
            _round_state(0, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
            _round_state(1, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
            _round_state(2, {"agent_a": _opinion("cats"), "agent_b": _opinion("dogs")}),
            _round_state(3, {"agent_a": _opinion("cats"), "agent_b": _opinion("cats")}),
        ]
        # No challenges for any round, B adopts in round 3
        influences = [
            {},
            {},
            {},
            {"agent_b": ["agent_a"]},
        ]

        deltas = self.tracker.compute_deltas(states, influences, current_round=3)

        assert "agent_a" in deltas
        expected = UNCHALLENGED_BONUS + ADOPTION_BONUS  # 0.03 + 0.05 = 0.08
        assert deltas["agent_a"].delta == pytest.approx(expected)
        assert "unchallenged" in deltas["agent_a"].reason
        assert "adopted" in deltas["agent_a"].reason


# ---------------------------------------------------------------------------
# ConfidenceDelta dataclass tests
# ---------------------------------------------------------------------------


class TestConfidenceDelta:
    def test_fields_accessible(self):
        d = ConfidenceDelta(agent_id="a1", delta=-0.05, reason="challenged")
        assert d.agent_id == "a1"
        assert d.delta == -0.05
        assert d.reason == "challenged"

    def test_slots(self):
        """ConfidenceDelta uses slots for memory efficiency."""
        d = ConfidenceDelta(agent_id="a", delta=0.0, reason="")
        assert hasattr(d, "__slots__")
