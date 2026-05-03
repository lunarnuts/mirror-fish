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
