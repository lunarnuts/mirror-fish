"""Tests for OvertonTracker — Overton window dynamics with Jaccard distance."""

import pytest

from mirrorfish.engine.overton import OvertonTracker, _jaccard_similarity
from mirrorfish.models_v2 import AuthorityState, CredibilityScore


def _make_authority_state(
    agent_id: str, effective_authority: float
) -> AuthorityState:
    """Helper to create an AuthorityState with specified effective authority."""
    return AuthorityState(
        agent_id=agent_id,
        credibility=CredibilityScore(
            base_authority=effective_authority,
            dynamic_credibility=effective_authority,
            effective_authority=effective_authority,
        ),
    )


# --- Jaccard similarity tests ---


class TestJaccardSimilarity:
    def test_identical_strings(self):
        assert _jaccard_similarity("hello world", "hello world") == 1.0

    def test_no_overlap(self):
        assert _jaccard_similarity("alpha beta", "gamma delta") == 0.0

    def test_partial_overlap(self):
        # "climate change policy" vs "climate policy reform"
        # intersection: {climate, policy} = 2
        # union: {climate, change, policy, reform} = 4
        result = _jaccard_similarity("climate change policy", "climate policy reform")
        assert result == pytest.approx(0.5)

    def test_case_insensitive(self):
        assert _jaccard_similarity("Hello World", "hello world") == 1.0

    def test_both_empty(self):
        assert _jaccard_similarity("", "") == 0.0

    def test_one_empty(self):
        assert _jaccard_similarity("hello", "") == 0.0
        assert _jaccard_similarity("", "hello") == 0.0

    def test_single_word_match(self):
        assert _jaccard_similarity("economy", "economy") == 1.0

    def test_single_word_no_match(self):
        assert _jaccard_similarity("economy", "climate") == 0.0

    def test_subset_relationship(self):
        # "free trade" vs "free trade agreement"
        # intersection: {free, trade} = 2
        # union: {free, trade, agreement} = 3
        result = _jaccard_similarity("free trade", "free trade agreement")
        assert result == pytest.approx(2.0 / 3.0)

    def test_duplicate_words_in_string(self):
        # Sets deduplicate, so "the the the" → {"the"}
        result = _jaccard_similarity("the the the", "the")
        assert result == 1.0

    def test_long_positions(self):
        a = "we should implement comprehensive climate change mitigation strategies"
        b = "comprehensive strategies for climate adaptation and mitigation"
        # intersection: {comprehensive, climate, mitigation, strategies} = 4
        # union: {we, should, implement, comprehensive, climate, change, mitigation, strategies, for, adaptation, and} = 11
        result = _jaccard_similarity(a, b)
        assert result == pytest.approx(4.0 / 11.0)


# --- Initialization tests ---


class TestOvertonTrackerInitialization:
    def test_initialize_with_positions(self):
        tracker = OvertonTracker()
        tracker.initialize(["free trade", "regulated markets", "protectionism"])
        window = tracker.get_window()
        assert len(window.window_positions) == 3
        assert "free trade" in window.window_positions
        assert window.center_position == "free trade"  # first position
        assert window.center_authority == 0.0

    def test_initialize_empty(self):
        tracker = OvertonTracker()
        tracker.initialize([])
        window = tracker.get_window()
        assert window.window_positions == []
        assert window.center_position == ""
        assert window.center_authority == 0.0

    def test_default_thresholds(self):
        tracker = OvertonTracker()
        assert tracker._authority_threshold == 0.7
        assert tracker._inclusion_threshold == 0.3

    def test_custom_thresholds(self):
        tracker = OvertonTracker(authority_threshold=0.5, inclusion_threshold=0.4)
        assert tracker._authority_threshold == 0.5
        assert tracker._inclusion_threshold == 0.4


# --- is_within_window tests ---


class TestIsWithinWindow:
    def test_exact_match(self):
        tracker = OvertonTracker()
        tracker.initialize(["free trade policy"])
        assert tracker.is_within_window("free trade policy") is True

    def test_high_overlap_within(self):
        tracker = OvertonTracker(inclusion_threshold=0.3)
        tracker.initialize(["climate change mitigation policy"])
        # "climate mitigation policy" vs "climate change mitigation policy"
        # intersection: {climate, mitigation, policy} = 3
        # union: {climate, change, mitigation, policy} = 4
        # similarity = 0.75 ≥ 0.3
        assert tracker.is_within_window("climate mitigation policy") is True

    def test_low_overlap_outside(self):
        tracker = OvertonTracker(inclusion_threshold=0.3)
        tracker.initialize(["free trade agreement"])
        # "military defense spending" vs "free trade agreement"
        # intersection: {} = 0
        # similarity = 0.0 < 0.3
        assert tracker.is_within_window("military defense spending") is False

    def test_empty_window_returns_false(self):
        tracker = OvertonTracker()
        tracker.initialize([])
        assert tracker.is_within_window("anything") is False

    def test_borderline_similarity_at_threshold(self):
        # Construct a case where similarity is exactly at threshold
        tracker = OvertonTracker(inclusion_threshold=0.5)
        tracker.initialize(["alpha beta gamma delta"])
        # "alpha beta epsilon zeta" vs "alpha beta gamma delta"
        # intersection: {alpha, beta} = 2
        # union: {alpha, beta, gamma, delta, epsilon, zeta} = 6
        # similarity = 2/6 ≈ 0.333 < 0.5
        assert tracker.is_within_window("alpha beta epsilon zeta") is False

    def test_multiple_window_positions_any_match(self):
        tracker = OvertonTracker(inclusion_threshold=0.3)
        tracker.initialize(["free trade", "protectionism", "regulated markets"])
        # "free trade agreements" → close to "free trade" (sim = 2/3 ≈ 0.67)
        assert tracker.is_within_window("free trade agreements") is True


# --- Window shifting tests ---


class TestWindowShifting:
    def test_high_authority_shifts_window(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["free trade"])

        agent_positions = {"agent_a": "military intervention policy"}
        authority_states = {"agent_a": _make_authority_state("agent_a", 0.8)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert "military intervention policy" in window.window_positions

    def test_low_authority_does_not_shift(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["free trade"])

        agent_positions = {"agent_b": "radical revolution now"}
        authority_states = {"agent_b": _make_authority_state("agent_b", 0.3)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert "radical revolution now" not in window.window_positions
        assert len(window.window_positions) == 1  # unchanged

    def test_position_within_window_does_not_duplicate(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["free trade policy"])

        # Same position (exact match) → should not be added again
        agent_positions = {"agent_a": "free trade policy"}
        authority_states = {"agent_a": _make_authority_state("agent_a", 0.9)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert len(window.window_positions) == 1

    def test_center_updates_to_highest_authority(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["free trade", "protectionism"])

        # Agent with high authority supports "protectionism"
        agent_positions = {"agent_a": "protectionism"}
        authority_states = {"agent_a": _make_authority_state("agent_a", 0.9)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert window.center_position == "protectionism"
        assert window.center_authority == 0.9

    def test_multiple_agents_multiple_shifts(self):
        tracker = OvertonTracker(authority_threshold=0.6)
        tracker.initialize(["moderate policy"])

        agent_positions = {
            "agent_a": "abolish all taxation immediately",
            "agent_b": "universal basic income forever",
            "agent_c": "moderate policy reform",  # within window (shares "moderate" and "policy")
        }
        authority_states = {
            "agent_a": _make_authority_state("agent_a", 0.8),
            "agent_b": _make_authority_state("agent_b", 0.7),
            "agent_c": _make_authority_state("agent_c", 0.9),
        }

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        # Both distinct-from-window positions should be added
        assert "abolish all taxation immediately" in window.window_positions
        assert "universal basic income forever" in window.window_positions

    def test_empty_agent_positions(self):
        tracker = OvertonTracker()
        tracker.initialize(["free trade"])
        tracker.update_after_round({}, {})
        window = tracker.get_window()
        assert len(window.window_positions) == 1  # unchanged

    def test_agent_with_empty_position_string_ignored(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["free trade"])

        agent_positions = {"agent_a": ""}
        authority_states = {"agent_a": _make_authority_state("agent_a", 0.9)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert len(window.window_positions) == 1

    def test_agent_missing_from_authority_states_ignored(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["free trade"])

        agent_positions = {"agent_a": "radical position"}
        authority_states = {}  # agent_a not present

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert len(window.window_positions) == 1  # unchanged

    def test_center_updates_across_multiple_rounds(self):
        tracker = OvertonTracker(authority_threshold=0.5)
        tracker.initialize(["position alpha"])

        # Round 1: agent_a supports position alpha with moderate authority
        tracker.update_after_round(
            {"agent_a": "position alpha"},
            {"agent_a": _make_authority_state("agent_a", 0.6)},
        )
        window = tracker.get_window()
        assert window.center_position == "position alpha"
        assert window.center_authority == 0.6

        # Round 2: agent_b adds new position with higher authority
        tracker.update_after_round(
            {"agent_b": "position beta completely different"},
            {"agent_b": _make_authority_state("agent_b", 0.9)},
        )
        window = tracker.get_window()
        assert window.center_position == "position beta completely different"
        assert window.center_authority == 0.9

    def test_exact_authority_threshold_triggers_shift(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["base position"])

        agent_positions = {"agent_a": "completely new topic"}
        authority_states = {"agent_a": _make_authority_state("agent_a", 0.7)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert "completely new topic" in window.window_positions

    def test_just_below_authority_threshold_no_shift(self):
        tracker = OvertonTracker(authority_threshold=0.7)
        tracker.initialize(["base position"])

        agent_positions = {"agent_a": "completely new topic"}
        authority_states = {"agent_a": _make_authority_state("agent_a", 0.699)}

        tracker.update_after_round(agent_positions, authority_states)
        window = tracker.get_window()
        assert "completely new topic" not in window.window_positions


# --- get_window tests ---


class TestGetWindow:
    def test_returns_overton_window_model(self):
        tracker = OvertonTracker()
        tracker.initialize(["pos1", "pos2"])
        window = tracker.get_window()
        assert hasattr(window, "center_position")
        assert hasattr(window, "center_authority")
        assert hasattr(window, "window_positions")

    def test_window_is_snapshot_not_reference(self):
        tracker = OvertonTracker()
        tracker.initialize(["pos1"])
        window = tracker.get_window()
        window.window_positions.append("injected")
        # Internal state should not be affected
        assert "injected" not in tracker.get_window().window_positions
