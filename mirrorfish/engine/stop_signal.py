"""Stop signal — combines convergence detection with round cap.

StopSignal is the single object injected into RoundController to decide
when a simulation should halt. It delegates convergence detection to
ConvergenceDetector and also enforces a hard round cap.
"""

from __future__ import annotations

from typing import Literal

from mirrorfish.engine.convergence import ConvergenceDetector
from mirrorfish.models import RoundState


class StopSignal:
    """Decides whether the simulation should stop.

    Priority: convergence is checked first. If convergence fires at the
    same round as the round cap, stop_reason reports 'convergence'.

    Args:
        convergence_detector: Stateful detector tracking cluster stability.
        max_rounds: Hard round cap — stop at or beyond this round number.
    """

    def __init__(
        self,
        convergence_detector: ConvergenceDetector,
        max_rounds: int,
    ) -> None:
        self._detector = convergence_detector
        self._max_rounds = max_rounds
        self._stop_reason: Literal["convergence", "round_cap"] | None = None

    @property
    def stop_reason(self) -> Literal["convergence", "round_cap"] | None:
        """Why the simulation stopped, or None if still running."""
        return self._stop_reason

    def should_stop(self, round_state: RoundState) -> bool:
        """Evaluate whether the simulation should halt after this round.

        Checks convergence first (which also sets convergence_score on
        the round_state as a side-effect). If convergence fires, reason
        is 'convergence'. Otherwise, if round_number >= max_rounds,
        reason is 'round_cap'.

        Returns:
            True if the simulation should stop.
        """
        converged = self._detector.check_convergence(round_state)

        if converged:
            self._stop_reason = "convergence"
            return True

        if round_state.round_number >= self._max_rounds:
            self._stop_reason = "round_cap"
            return True

        return False
