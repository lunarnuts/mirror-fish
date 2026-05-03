"""Tests for StopSignal — dual stop logic (convergence + round cap)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mirrorfish.engine.convergence import ConvergenceDetector
from mirrorfish.engine.stop_signal import StopSignal
from mirrorfish.models import Opinion, RoundState


def _make_round_state(round_number: int, opinions: dict[str, Opinion] | None = None) -> RoundState:
    """Helper to create a RoundState for testing."""
    ops = opinions or {}
    return RoundState(
        round_number=round_number,
        completed_tasks=len(ops),
        total_tasks=len(ops),
        opinions=ops,
    )


class TestStopOnConvergence:
    """StopSignal stops when ConvergenceDetector reports convergence."""

    def test_stops_when_convergence_detected(self):
        """Should stop and report 'convergence' when detector returns True."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = True

        signal = StopSignal(convergence_detector=detector, max_rounds=10)
        state = _make_round_state(round_number=3)

        result = signal.should_stop(state)

        assert result is True
        assert signal.stop_reason == "convergence"
        detector.check_convergence.assert_called_once_with(state)

    def test_no_stop_when_convergence_not_detected_and_below_cap(self):
        """Should not stop when detector returns False and below round cap."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = False

        signal = StopSignal(convergence_detector=detector, max_rounds=10)
        state = _make_round_state(round_number=3)

        result = signal.should_stop(state)

        assert result is False
        assert signal.stop_reason is None


class TestStopOnRoundCap:
    """StopSignal stops when round_number reaches max_rounds."""

    def test_stops_at_round_cap(self):
        """Should stop and report 'round_cap' when round_number == max_rounds."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = False

        signal = StopSignal(convergence_detector=detector, max_rounds=5)
        state = _make_round_state(round_number=5)

        result = signal.should_stop(state)

        assert result is True
        assert signal.stop_reason == "round_cap"

    def test_stops_beyond_round_cap(self):
        """Should stop when round_number > max_rounds (defensive)."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = False

        signal = StopSignal(convergence_detector=detector, max_rounds=5)
        state = _make_round_state(round_number=7)

        result = signal.should_stop(state)

        assert result is True
        assert signal.stop_reason == "round_cap"


class TestConvergencePriorityOverRoundCap:
    """When both convergence and round cap fire simultaneously, convergence wins."""

    def test_convergence_takes_priority(self):
        """At max_rounds with convergence true, stop_reason is 'convergence'."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = True

        signal = StopSignal(convergence_detector=detector, max_rounds=5)
        state = _make_round_state(round_number=5)

        result = signal.should_stop(state)

        assert result is True
        assert signal.stop_reason == "convergence"


class TestStopReasonTracking:
    """stop_reason correctly reflects the cause through multiple calls."""

    def test_reason_none_when_no_stop(self):
        """stop_reason is None before any stop condition fires."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = False

        signal = StopSignal(convergence_detector=detector, max_rounds=10)
        assert signal.stop_reason is None

    def test_reason_updates_on_first_stop(self):
        """stop_reason is set on the call that triggers the stop."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = False

        signal = StopSignal(convergence_detector=detector, max_rounds=3)

        # Round 1 — no stop
        signal.should_stop(_make_round_state(1))
        assert signal.stop_reason is None

        # Round 2 — no stop
        signal.should_stop(_make_round_state(2))
        assert signal.stop_reason is None

        # Round 3 — hits cap
        result = signal.should_stop(_make_round_state(3))
        assert result is True
        assert signal.stop_reason == "round_cap"


class TestNoStopCondition:
    """Neither condition met — simulation continues."""

    def test_continues_when_below_cap_and_no_convergence(self):
        """should_stop returns False when both conditions are unmet."""
        detector = MagicMock(spec=ConvergenceDetector)
        detector.check_convergence.return_value = False

        signal = StopSignal(convergence_detector=detector, max_rounds=10)

        for round_num in range(1, 10):
            state = _make_round_state(round_num)
            result = signal.should_stop(state)
            assert result is False

        assert signal.stop_reason is None


class TestIntegrationWithRealDetector:
    """Integration test using the real ConvergenceDetector."""

    def test_convergence_after_stability_rounds(self):
        """Real detector triggers convergence after stability_rounds above threshold."""
        detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
        signal = StopSignal(convergence_detector=detector, max_rounds=10)

        # Create opinions where 40% agree (above 35% threshold)
        agreeing_opinion = Opinion(position="cats are best", confidence=0.9, reasoning="obvious")
        other_opinions = [
            Opinion(position=f"opinion {i}", confidence=0.5, reasoning="variety")
            for i in range(6)
        ]

        def _make_converging_state(round_num: int) -> RoundState:
            opinions = {}
            # 4 out of 10 agree → 40% cluster
            for i in range(4):
                opinions[f"agent-{i}"] = agreeing_opinion
            for i, op in enumerate(other_opinions):
                opinions[f"agent-{i + 4}"] = op
            return RoundState(
                round_number=round_num,
                completed_tasks=10,
                total_tasks=10,
                opinions=opinions,
            )

        # Rounds 1 and 2: above threshold but not yet stable
        assert signal.should_stop(_make_converging_state(1)) is False
        assert signal.should_stop(_make_converging_state(2)) is False

        # Round 3: stability_rounds reached → convergence
        assert signal.should_stop(_make_converging_state(3)) is True
        assert signal.stop_reason == "convergence"

    def test_round_cap_when_convergence_never_fires(self):
        """When opinions are always diverse, stops at round cap."""
        detector = ConvergenceDetector(threshold=0.35, stability_rounds=3)
        signal = StopSignal(convergence_detector=detector, max_rounds=5)

        def _make_diverse_state(round_num: int) -> RoundState:
            opinions = {
                f"agent-{i}": Opinion(
                    position=f"unique position {i} round {round_num}",
                    confidence=0.5,
                    reasoning="diverse",
                )
                for i in range(10)
            }
            return RoundState(
                round_number=round_num,
                completed_tasks=10,
                total_tasks=10,
                opinions=opinions,
            )

        # Rounds 1-4: no convergence, below cap
        for r in range(1, 5):
            assert signal.should_stop(_make_diverse_state(r)) is False

        # Round 5: hits cap
        assert signal.should_stop(_make_diverse_state(5)) is True
        assert signal.stop_reason == "round_cap"
