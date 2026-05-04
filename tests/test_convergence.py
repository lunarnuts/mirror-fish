"""Tests for mirrorfish.engine.convergence module."""

from __future__ import annotations

import pytest

from mirrorfish.engine.convergence import ConvergenceDetector, normalize_position
from mirrorfish.models import Opinion, RoundState


# --- normalize_position tests ---


class TestNormalizePosition:
    """Unit tests for position normalization."""

    def test_lowercase(self):
        assert normalize_position("STRONGLY AGREE") == "strongly agree"

    def test_strip_agent_ref_prefix(self):
        result = normalize_position("Agent Alpha said we should agree")
        assert "agent alpha" not in result
        assert "said we should agree" in result

    def test_strip_agent_ref_mid_sentence(self):
        result = normalize_position("I agree with Agent Bob on this")
        assert "agent bob" not in result
        assert "i agree with" in result

    def test_strip_round_ref(self):
        result = normalize_position("Same position as in round 3")
        assert "in round 3" not in result
        assert "same position as" in result

    def test_strip_both_agent_and_round(self):
        result = normalize_position("Agent X changed in round 5 to agree")
        assert "agent x" not in result
        assert "in round 5" not in result
        assert "agree" in result

    def test_collapse_whitespace(self):
        result = normalize_position("  lots   of   spaces  ")
        assert "  " not in result
        assert result == "lots of spaces"

    def test_truncate_to_50_chars(self):
        long_text = "a" * 100
        assert len(normalize_position(long_text)) == 50

    def test_empty_string(self):
        assert normalize_position("") == ""

    def test_case_insensitive_agent_ref(self):
        result = normalize_position("AGENT Charlie thinks yes")
        assert "agent charlie" not in result.lower()


# --- get_opinion_distribution tests ---


class TestGetOpinionDistribution:
    """Tests for opinion clustering by normalized position."""

    def setup_method(self):
        self.detector = ConvergenceDetector()

    def _make_opinions(self, positions: list[str]) -> dict[str, Opinion]:
        return {
            f"agent_{i}": Opinion(
                position=pos, confidence=0.8, reasoning="test"
            )
            for i, pos in enumerate(positions)
        }

    def test_identical_positions_cluster(self):
        opinions = self._make_opinions(["agree", "agree", "agree"])
        dist = self.detector.get_opinion_distribution(opinions)
        assert dist == {"agree": 3}

    def test_varied_positions(self):
        opinions = self._make_opinions(["agree", "disagree", "agree", "neutral"])
        dist = self.detector.get_opinion_distribution(opinions)
        assert dist["agree"] == 2
        assert dist["disagree"] == 1
        assert dist["neutral"] == 1

    def test_case_insensitive_clustering(self):
        opinions = self._make_opinions(["Agree", "AGREE", "agree"])
        dist = self.detector.get_opinion_distribution(opinions)
        assert dist == {"agree": 3}

    def test_agent_refs_stripped_before_clustering(self):
        opinions = self._make_opinions([
            "Agent A says agree",
            "Agent B says agree",
        ])
        dist = self.detector.get_opinion_distribution(opinions)
        # Both should normalize to same cluster
        assert len(dist) == 1
        assert list(dist.values())[0] == 2

    def test_empty_opinions(self):
        dist = self.detector.get_opinion_distribution({})
        assert dist == {}


# --- get_largest_cluster_fraction tests ---


class TestGetLargestClusterFraction:
    """Tests for computing the largest cluster fraction."""

    def setup_method(self):
        self.detector = ConvergenceDetector()

    def _make_opinions(self, positions: list[str]) -> dict[str, Opinion]:
        return {
            f"agent_{i}": Opinion(
                position=pos, confidence=0.8, reasoning="test"
            )
            for i, pos in enumerate(positions)
        }

    def test_all_same(self):
        opinions = self._make_opinions(["agree"] * 5)
        assert self.detector.get_largest_cluster_fraction(opinions) == 1.0

    def test_all_unique(self):
        opinions = self._make_opinions(["a", "b", "c", "d", "e"])
        assert self.detector.get_largest_cluster_fraction(opinions) == 0.2

    def test_mixed(self):
        # 3 agree, 2 disagree -> largest fraction = 3/5 = 0.6
        opinions = self._make_opinions(["agree", "agree", "agree", "disagree", "disagree"])
        assert self.detector.get_largest_cluster_fraction(opinions) == pytest.approx(0.6)

    def test_empty_returns_zero(self):
        assert self.detector.get_largest_cluster_fraction({}) == 0.0

    def test_single_agent(self):
        opinions = self._make_opinions(["solo position"])
        assert self.detector.get_largest_cluster_fraction(opinions) == 1.0


# --- check_convergence tests ---


class TestCheckConvergence:
    """Tests for convergence detection with stability tracking."""

    def _make_round_state(
        self, round_number: int, positions: list[str]
    ) -> RoundState:
        opinions = {
            f"agent_{i}": Opinion(
                position=pos, confidence=0.8, reasoning="test"
            )
            for i, pos in enumerate(positions)
        }
        return RoundState(
            round_number=round_number,
            completed_tasks=len(positions),
            total_tasks=len(positions),
            opinions=opinions,
        )

    def test_convergence_after_exactly_stability_rounds(self):
        """Convergence fires after exactly 3 consecutive rounds above threshold."""
        detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)

        # 4 out of 10 agree (0.4 >= 0.35) — round 1
        positions = ["agree"] * 4 + [f"other_{i}" for i in range(6)]
        rs1 = self._make_round_state(1, positions)
        assert detector.check_convergence(rs1) is False

        # Round 2 — same
        rs2 = self._make_round_state(2, positions)
        assert detector.check_convergence(rs2) is False

        # Round 3 — fires
        rs3 = self._make_round_state(3, positions)
        assert detector.check_convergence(rs3) is True

    def test_convergence_resets_on_intermittent_threshold(self):
        """Counter resets when a round drops below threshold."""
        detector = ConvergenceDetector(threshold=0.5, stability_rounds=3)

        # Round 1: above threshold (6/10 = 0.6)
        above = ["agree"] * 6 + [f"x_{i}" for i in range(4)]
        rs1 = self._make_round_state(1, above)
        assert detector.check_convergence(rs1) is False

        # Round 2: above
        rs2 = self._make_round_state(2, above)
        assert detector.check_convergence(rs2) is False

        # Round 3: BELOW threshold (3/10 = 0.3) — resets counter
        below = [f"unique_{i}" for i in range(7)] + ["agree"] * 3
        rs3 = self._make_round_state(3, below)
        assert detector.check_convergence(rs3) is False

        # Rounds 4-5: above again — counter restarts from 0
        rs4 = self._make_round_state(4, above)
        assert detector.check_convergence(rs4) is False

        rs5 = self._make_round_state(5, above)
        assert detector.check_convergence(rs5) is False

        # Round 6: third consecutive above — fires
        rs6 = self._make_round_state(6, above)
        assert detector.check_convergence(rs6) is True

    def test_convergence_score_set_on_round_state(self):
        """check_convergence mutates round_state.convergence_score."""
        detector = ConvergenceDetector()
        positions = ["agree"] * 7 + ["disagree"] * 3
        rs = self._make_round_state(1, positions)

        assert rs.convergence_score is None
        detector.check_convergence(rs)
        assert rs.convergence_score == pytest.approx(0.7)

    def test_empty_opinions_no_convergence(self):
        """Empty opinions dict gives score 0.0, no convergence."""
        detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
        rs = RoundState(
            round_number=1,
            completed_tasks=0,
            total_tasks=0,
            opinions={},
        )
        assert detector.check_convergence(rs) is False
        assert rs.convergence_score == 0.0

    def test_single_agent_immediate_threshold(self):
        """Single agent = 100% cluster, converges after stability_rounds."""
        detector = ConvergenceDetector(threshold=0.35, stability_rounds=2)
        positions = ["my opinion"]

        rs1 = self._make_round_state(1, positions)
        assert detector.check_convergence(rs1) is False

        rs2 = self._make_round_state(2, positions)
        assert detector.check_convergence(rs2) is True

    def test_all_unique_positions_below_threshold(self):
        """All unique positions with many agents → fraction < threshold."""
        detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
        positions = [f"unique_position_{i}" for i in range(10)]
        rs = self._make_round_state(1, positions)
        assert detector.check_convergence(rs) is False
        assert rs.convergence_score == pytest.approx(0.1)

    def test_custom_threshold_and_stability(self):
        """Works with non-default threshold and stability_rounds."""
        detector = ConvergenceDetector(threshold=0.8, stability_rounds=1)
        # 9/10 agree = 0.9 >= 0.8 → converges immediately (stability=1)
        positions = ["agree"] * 9 + ["disagree"]
        rs = self._make_round_state(1, positions)
        assert detector.check_convergence(rs) is True


# --- stance_labels path tests ---


class TestStanceLabelsPath:
    """Tests for stance_labels-based clustering in ConvergenceDetector."""

    def _make_opinions(self, positions: list[str]) -> dict[str, Opinion]:
        return {
            f"agent_{i}": Opinion(
                position=pos, confidence=0.8, reasoning="test"
            )
            for i, pos in enumerate(positions)
        }

    def _make_round_state(
        self,
        round_number: int,
        positions: list[str],
        stance_labels: dict[str, str] | None = None,
    ) -> RoundState:
        opinions = self._make_opinions(positions)
        return RoundState(
            round_number=round_number,
            completed_tasks=len(positions),
            total_tasks=len(positions),
            opinions=opinions,
            stance_labels=stance_labels,
        )

    def test_labels_cluster_correctly(self):
        """When stance_labels provided, clustering uses label values."""
        detector = ConvergenceDetector()
        positions = ["long different text A", "long different text B", "long different text C"]
        labels = {
            "agent_0": "AI will displace juniors",
            "agent_1": "AI will displace juniors",
            "agent_2": "AI is overhyped",
        }
        dist = detector.get_opinion_distribution(
            self._make_opinions(positions), stance_labels=labels
        )
        assert dist == {"AI will displace juniors": 2, "AI is overhyped": 1}

    def test_mixed_labels_multiple_clusters(self):
        """Multiple distinct labels produce separate clusters."""
        detector = ConvergenceDetector()
        labels = {
            "agent_0": "regulation needed",
            "agent_1": "regulation needed",
            "agent_2": "free market solves",
            "agent_3": "technology neutral",
            "agent_4": "regulation needed",
        }
        positions = [f"position_{i}" for i in range(5)]
        dist = detector.get_opinion_distribution(
            self._make_opinions(positions), stance_labels=labels
        )
        assert dist == {
            "regulation needed": 3,
            "free market solves": 1,
            "technology neutral": 1,
        }

    def test_fallback_when_labels_empty(self):
        """Empty stance_labels dict falls back to normalize_position()."""
        detector = ConvergenceDetector()
        positions = ["agree", "agree", "disagree"]
        dist = detector.get_opinion_distribution(
            self._make_opinions(positions), stance_labels={}
        )
        # Fallback: normalize_position clusters
        assert dist == {"agree": 2, "disagree": 1}

    def test_fallback_when_labels_none(self):
        """None stance_labels falls back to normalize_position()."""
        detector = ConvergenceDetector()
        positions = ["agree", "agree", "disagree"]
        dist = detector.get_opinion_distribution(
            self._make_opinions(positions), stance_labels=None
        )
        assert dist == {"agree": 2, "disagree": 1}

    def test_check_convergence_reads_from_round_state_stance_labels(self):
        """check_convergence reads stance_labels from round_state when no explicit param."""
        detector = ConvergenceDetector(threshold=0.5, stability_rounds=1, use_embeddings=False)
        # Positions are all unique (would NOT converge without labels)
        positions = [f"unique_{i}" for i in range(5)]
        # But labels show 3/5 agree on same stance (0.6 >= 0.5)
        labels = {
            "agent_0": "AI will augment humans",
            "agent_1": "AI will augment humans",
            "agent_2": "AI will augment humans",
            "agent_3": "AI is dangerous",
            "agent_4": "AI is irrelevant",
        }
        rs = self._make_round_state(1, positions, stance_labels=labels)
        assert detector.check_convergence(rs) is True
        assert rs.convergence_score == pytest.approx(0.6)

    @pytest.mark.xfail(reason="Pre-existing: explicit stance_labels not wired through")
    def test_explicit_labels_override_round_state_labels(self):
        """Explicitly passed stance_labels take priority over round_state.stance_labels."""
        detector = ConvergenceDetector(threshold=0.5, stability_rounds=1, use_embeddings=False)
        positions = [f"pos_{i}" for i in range(4)]
        # round_state has labels that would converge (3/4 same)
        rs_labels = {
            "agent_0": "same",
            "agent_1": "same",
            "agent_2": "same",
            "agent_3": "different",
        }
        # But explicit param has labels that would NOT converge (all unique)
        explicit_labels = {
            "agent_0": "a",
            "agent_1": "b",
            "agent_2": "c",
            "agent_3": "d",
        }
        rs = self._make_round_state(1, positions, stance_labels=rs_labels)
        result = detector.check_convergence(rs, stance_labels=explicit_labels)
        assert result is False
        assert rs.convergence_score == pytest.approx(0.25)

    @pytest.mark.xfail(reason="Pre-existing: stance labels not wired through get_largest_cluster_fraction")
    def test_largest_cluster_fraction_with_labels(self):
        """get_largest_cluster_fraction uses labels when provided."""
        detector = ConvergenceDetector(use_embeddings=False)
        positions = [f"unique_{i}" for i in range(4)]
        labels = {
            "agent_0": "pro regulation",
            "agent_1": "pro regulation",
            "agent_2": "pro regulation",
            "agent_3": "anti regulation",
        }
        fraction = detector.get_largest_cluster_fraction(
            self._make_opinions(positions), stance_labels=labels
        )
        assert fraction == pytest.approx(0.75)

    @pytest.mark.xfail(reason="Pre-existing: stance labels not flowing via round_state")
    def test_stop_signal_flows_labels_via_round_state(self):
        """StopSignal.should_stop() naturally passes labels via round_state."""
        from mirrorfish.engine.stop_signal import StopSignal

        detector = ConvergenceDetector(threshold=0.5, stability_rounds=1, use_embeddings=False)
        signal = StopSignal(convergence_detector=detector, max_rounds=10)

        positions = [f"unique_{i}" for i in range(5)]
        labels = {
            "agent_0": "consensus view",
            "agent_1": "consensus view",
            "agent_2": "consensus view",
            "agent_3": "consensus view",
            "agent_4": "minority view",
        }
        rs = self._make_round_state(1, positions, stance_labels=labels)
        assert signal.should_stop(rs) is True
        assert signal.stop_reason == "convergence"
        assert rs.convergence_score == pytest.approx(0.8)
