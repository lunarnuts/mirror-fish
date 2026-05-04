"""Tests for CoalitionTracker formation and dissolution logic."""

import pytest

from mirrorfish.engine.actions import ActionEffects
from mirrorfish.engine.coalition import CoalitionTracker


def _effects_with_coalition_signals(
    signals: dict[str, list[str]],
    amplifications: dict[str, list[str]] | None = None,
) -> ActionEffects:
    """Helper to build ActionEffects with coalition signals and optional amplifications."""
    return ActionEffects(
        coalition_signals=signals,
        amplifications=amplifications or {},
    )


def _mutual_coalition_effects(agent_a: str, agent_b: str) -> ActionEffects:
    """Helper: mutual COALITION signals between two agents."""
    return ActionEffects(
        coalition_signals={agent_b: [agent_a], agent_a: [agent_b]},
    )


def _mutual_amplify_effects(agent_a: str, agent_b: str) -> ActionEffects:
    """Helper: mutual AMPLIFY between two agents."""
    return ActionEffects(
        amplifications={agent_b: [agent_a], agent_a: [agent_b]},
    )


class TestCoalitionFormation:
    """Tests for coalition formation from mutual support signals."""

    def test_no_formation_after_single_round(self):
        """One round of mutual support with formation_rounds=2 → no coalition."""
        tracker = CoalitionTracker(formation_rounds=2)
        effects = _mutual_coalition_effects("A", "B")
        result = tracker.update_after_round(effects, round_number=1)
        assert len(result) == 0

    def test_formation_after_two_rounds_mutual_coalition(self):
        """Two consecutive rounds of mutual COALITION signals → coalition formed."""
        tracker = CoalitionTracker(formation_rounds=2)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        result = tracker.update_after_round(effects, round_number=2)
        assert len(result) == 1
        coalition = result[0]
        assert set(coalition.member_ids) == {"A", "B"}
        assert coalition.formed_round == 2
        assert coalition.strength == 1.0

    def test_formation_after_three_rounds_when_threshold_is_three(self):
        """formation_rounds=3 requires three consecutive rounds."""
        tracker = CoalitionTracker(formation_rounds=3)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        result2 = tracker.update_after_round(effects, round_number=2)
        assert len(result2) == 0
        result3 = tracker.update_after_round(effects, round_number=3)
        assert len(result3) == 1

    def test_formation_from_mutual_amplify(self):
        """Mutual AMPLIFY also triggers coalition formation."""
        tracker = CoalitionTracker(formation_rounds=2)
        effects = _mutual_amplify_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        result = tracker.update_after_round(effects, round_number=2)
        assert len(result) == 1
        assert set(result[0].member_ids) == {"A", "B"}

    def test_formation_from_mixed_signals(self):
        """A→B COALITION + B→A AMPLIFY = mutual support."""
        tracker = CoalitionTracker(formation_rounds=2)
        effects = ActionEffects(
            coalition_signals={"B": ["A"]},
            amplifications={"A": ["B"]},
        )
        tracker.update_after_round(effects, round_number=1)
        result = tracker.update_after_round(effects, round_number=2)
        assert len(result) == 1
        assert set(result[0].member_ids) == {"A", "B"}

    def test_no_formation_unidirectional_signal(self):
        """Only A→B signal, no B→A signal → no mutual support → no formation."""
        tracker = CoalitionTracker(formation_rounds=2)
        effects = ActionEffects(coalition_signals={"B": ["A"]})
        tracker.update_after_round(effects, round_number=1)
        result = tracker.update_after_round(effects, round_number=2)
        assert len(result) == 0

    def test_no_formation_interrupted_signals(self):
        """Mutual support in round 1, nothing in round 2, mutual in round 3 → reset."""
        tracker = CoalitionTracker(formation_rounds=2)
        effects = _mutual_coalition_effects("A", "B")
        empty = ActionEffects()

        tracker.update_after_round(effects, round_number=1)
        tracker.update_after_round(empty, round_number=2)
        # Counter was reset — this is round 1 of a new streak
        result = tracker.update_after_round(effects, round_number=3)
        assert len(result) == 0
        # Now round 2 of new streak
        result = tracker.update_after_round(effects, round_number=4)
        assert len(result) == 1

    def test_coalition_id_auto_increments(self):
        """Each new coalition gets a unique ID."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects_ab = _mutual_coalition_effects("A", "B")
        effects_cd = _mutual_coalition_effects("C", "D")
        tracker.update_after_round(effects_ab, round_number=1)
        # Both form on same round
        combined = ActionEffects(
            coalition_signals={"D": ["C"], "C": ["D"]},
        )
        tracker.update_after_round(combined, round_number=2)
        coalitions = tracker.get_coalitions()
        ids = [c.coalition_id for c in coalitions]
        assert len(set(ids)) == len(ids)  # All unique

    def test_formation_rounds_one(self):
        """formation_rounds=1 means coalition forms on first mutual support."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = _mutual_coalition_effects("A", "B")
        result = tracker.update_after_round(effects, round_number=1)
        assert len(result) == 1

    def test_no_duplicate_coalition_for_same_pair(self):
        """Once A and B are in a coalition, re-signaling doesn't create another."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        result = tracker.update_after_round(effects, round_number=2)
        assert len(result) == 1  # Still just one coalition


class TestCoalitionExtension:
    """Tests for extending existing coalitions with new members."""

    def test_extend_coalition_with_new_member(self):
        """A-B coalition formed, then B-C mutual support → C joins."""
        tracker = CoalitionTracker(formation_rounds=1)
        # Form A-B coalition
        effects_ab = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects_ab, round_number=1)
        assert len(tracker.get_coalitions()) == 1

        # B-C mutual support
        effects_bc = _mutual_coalition_effects("B", "C")
        result = tracker.update_after_round(effects_bc, round_number=2)
        assert len(result) == 1
        assert set(result[0].member_ids) == {"A", "B", "C"}

    def test_agent_in_multiple_coalitions(self):
        """Two separate coalitions can coexist (A-B and C-D)."""
        tracker = CoalitionTracker(formation_rounds=2, dissolve_rounds=3)
        # A-B and C-D mutual support simultaneously in rounds 1-2
        effects = ActionEffects(
            coalition_signals={
                "B": ["A"],
                "A": ["B"],
                "D": ["C"],
                "C": ["D"],
            }
        )
        tracker.update_after_round(effects, round_number=1)
        tracker.update_after_round(effects, round_number=2)
        coalitions = tracker.get_coalitions()
        assert len(coalitions) == 2
        member_sets = [set(c.member_ids) for c in coalitions]
        assert {"A", "B"} in member_sets
        assert {"C", "D"} in member_sets


class TestCoalitionDissolution:
    """Tests for coalition dissolution from lack of support."""

    def test_dissolution_after_dissolve_rounds(self):
        """Coalition dissolves after dissolve_rounds without any mutual support."""
        tracker = CoalitionTracker(formation_rounds=1, dissolve_rounds=2)
        # Form coalition
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        assert len(tracker.get_coalitions()) == 1

        # No support for 2 rounds
        empty = ActionEffects()
        tracker.update_after_round(empty, round_number=2)
        assert len(tracker.get_coalitions()) == 1  # Not yet
        tracker.update_after_round(empty, round_number=3)
        assert len(tracker.get_coalitions()) == 0  # Dissolved

    def test_dissolution_counter_resets_on_support(self):
        """One round of no support, then support resumes → counter resets."""
        tracker = CoalitionTracker(formation_rounds=1, dissolve_rounds=2)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)

        # 1 round of silence
        empty = ActionEffects()
        tracker.update_after_round(empty, round_number=2)
        assert len(tracker.get_coalitions()) == 1

        # Resume support
        tracker.update_after_round(effects, round_number=3)
        assert len(tracker.get_coalitions()) == 1

        # 1 more round of silence — still shouldn't dissolve (counter reset)
        tracker.update_after_round(empty, round_number=4)
        assert len(tracker.get_coalitions()) == 1

    def test_dissolution_only_after_full_threshold(self):
        """dissolve_rounds=3 requires 3 consecutive rounds of no support."""
        tracker = CoalitionTracker(formation_rounds=1, dissolve_rounds=3)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)

        empty = ActionEffects()
        tracker.update_after_round(empty, round_number=2)
        tracker.update_after_round(empty, round_number=3)
        assert len(tracker.get_coalitions()) == 1  # Not yet (only 2 rounds)
        tracker.update_after_round(empty, round_number=4)
        assert len(tracker.get_coalitions()) == 0  # Now dissolved

    def test_partial_support_prevents_dissolution(self):
        """Multi-member coalition: support between any pair prevents dissolution."""
        tracker = CoalitionTracker(formation_rounds=1, dissolve_rounds=2)
        # Form A-B, then extend to A-B-C
        effects_ab = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects_ab, round_number=1)
        effects_bc = _mutual_coalition_effects("B", "C")
        tracker.update_after_round(effects_bc, round_number=2)
        assert len(tracker.get_coalitions()) == 1
        assert set(tracker.get_coalitions()[0].member_ids) == {"A", "B", "C"}

        # Only A-C support — still counts as coalition support
        effects_ac = _mutual_coalition_effects("A", "C")
        tracker.update_after_round(effects_ac, round_number=3)
        tracker.update_after_round(effects_ac, round_number=4)
        assert len(tracker.get_coalitions()) == 1  # Not dissolved


class TestEdgeCases:
    """Edge cases and degenerate inputs."""

    def test_empty_effects_no_crash(self):
        """Empty ActionEffects → no formation, no crash."""
        tracker = CoalitionTracker()
        result = tracker.update_after_round(ActionEffects(), round_number=1)
        assert result == []

    def test_empty_effects_increments_dissolution_counter(self):
        """Empty round with existing coalition → increments dissolution counter."""
        tracker = CoalitionTracker(formation_rounds=1, dissolve_rounds=2)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        assert len(tracker.get_coalitions()) == 1

        tracker.update_after_round(ActionEffects(), round_number=2)
        # Still exists (needs 2 rounds to dissolve)
        assert len(tracker.get_coalitions()) == 1

    def test_get_coalitions_returns_copy(self):
        """get_coalitions() returns a list copy, not the internal reference."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = _mutual_coalition_effects("A", "B")
        tracker.update_after_round(effects, round_number=1)
        result = tracker.get_coalitions()
        result.clear()
        assert len(tracker.get_coalitions()) == 1

    def test_many_agents_multiple_coalitions(self):
        """Several pairs forming coalitions simultaneously."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = ActionEffects(
            coalition_signals={
                "B": ["A"],
                "A": ["B"],
                "D": ["C"],
                "C": ["D"],
                "F": ["E"],
                "E": ["F"],
            }
        )
        result = tracker.update_after_round(effects, round_number=1)
        assert len(result) == 3
        member_sets = [set(c.member_ids) for c in result]
        assert {"A", "B"} in member_sets
        assert {"C", "D"} in member_sets
        assert {"E", "F"} in member_sets

    def test_self_targeting_has_no_effect(self):
        """A→A signal doesn't create mutual support with self."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = ActionEffects(coalition_signals={"A": ["A"]})
        result = tracker.update_after_round(effects, round_number=1)
        assert len(result) == 0

    def test_single_agent_signals_multiple_targets(self):
        """A signals B and C — not mutual unless B/C signal back."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = ActionEffects(coalition_signals={"B": ["A"], "C": ["A"]})
        result = tracker.update_after_round(effects, round_number=1)
        assert len(result) == 0  # No mutual support

    def test_coalition_strength_default(self):
        """Newly formed coalitions have strength 1.0."""
        tracker = CoalitionTracker(formation_rounds=1)
        effects = _mutual_coalition_effects("A", "B")
        result = tracker.update_after_round(effects, round_number=1)
        assert result[0].strength == 1.0
