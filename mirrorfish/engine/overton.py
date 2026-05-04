"""Overton window tracking with word-set (Jaccard) distance.

Tracks the range of positions considered 'acceptable' in the simulation.
High-authority agents can shift the window by taking positions outside it.
Distance between positions uses Jaccard similarity on word sets (D026).
"""

from __future__ import annotations

import logging

from mirrorfish.models_v2 import AuthorityState, OvertonWindow

logger = logging.getLogger(__name__)


def _jaccard_similarity(a: str, b: str) -> float:
    """Compute Jaccard similarity between two strings based on word sets.

    jaccard(A, B) = |A ∩ B| / |A ∪ B|

    Returns 0.0 if both strings are empty (degenerate case).
    """
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a and not words_b:
        return 0.0
    union = words_a | words_b
    if not union:
        return 0.0
    intersection = words_a & words_b
    return len(intersection) / len(union)


class OvertonTracker:
    """Tracks the Overton window and shifts it based on high-authority positions.

    A position is 'within the window' if its max Jaccard similarity to any
    window position ≥ inclusion_threshold.

    Window shifts when an agent with effective_authority ≥ authority_threshold
    takes a position outside the current window.

    Center position = the window position with highest associated authority.
    """

    def __init__(
        self,
        authority_threshold: float = 0.7,
        inclusion_threshold: float = 0.3,
    ) -> None:
        self._authority_threshold = authority_threshold
        self._inclusion_threshold = inclusion_threshold
        self._window_positions: list[str] = []
        self._center_position: str = ""
        self._center_authority: float = 0.0
        # Track which agent has highest authority for each position
        self._position_authority: dict[str, float] = {}

    def initialize(self, initial_positions: list[str]) -> None:
        """Set the initial window from starting positions.

        All positions are added; center defaults to first position with 0.0 authority.
        """
        self._window_positions = list(initial_positions)
        self._position_authority = {pos: 0.0 for pos in initial_positions}
        if initial_positions:
            self._center_position = initial_positions[0]
            self._center_authority = 0.0
        else:
            self._center_position = ""
            self._center_authority = 0.0
        logger.info(
            "Overton window initialized with %d positions", len(initial_positions)
        )

    def is_within_window(self, position: str) -> bool:
        """Check if a position falls within the current Overton window.

        A position is within the window if its max Jaccard similarity to any
        existing window position ≥ inclusion_threshold.

        Returns False for empty window (no positions to compare against).
        """
        if not self._window_positions:
            return False
        for wp in self._window_positions:
            if _jaccard_similarity(position, wp) >= self._inclusion_threshold:
                return True
        return False

    def update_after_round(
        self,
        agent_positions: dict[str, str],
        authority_states: dict[str, AuthorityState],
    ) -> None:
        """Process a round's positions and shift the window if warranted.

        For each agent:
        - If their effective_authority ≥ authority_threshold AND their position
          is NOT within the current window, add it to window_positions.
        - Update center to the position associated with the highest authority.

        Args:
            agent_positions: mapping of agent_id → position string
            authority_states: mapping of agent_id → AuthorityState
        """
        if not agent_positions:
            return

        for agent_id, position in agent_positions.items():
            if not position:
                continue
            state = authority_states.get(agent_id)
            if state is None:
                continue
            eff_auth = state.credibility.effective_authority

            # Track authority for positions already in window
            if self.is_within_window(position):
                # Update authority tracking for the best-matching window position
                best_match = self._find_best_match(position)
                if best_match is not None:
                    current = self._position_authority.get(best_match, 0.0)
                    if eff_auth > current:
                        self._position_authority[best_match] = eff_auth
            else:
                # Position is outside window — only shift if high authority
                if eff_auth >= self._authority_threshold:
                    self._window_positions.append(position)
                    self._position_authority[position] = eff_auth
                    logger.info(
                        "Overton window shifted: agent %s (authority=%.3f) added position '%s'",
                        agent_id,
                        eff_auth,
                        position[:50],
                    )

        # Update center to highest-authority position
        self._update_center()

    def get_window(self) -> OvertonWindow:
        """Return the current Overton window state."""
        return OvertonWindow(
            center_position=self._center_position,
            center_authority=self._center_authority,
            window_positions=list(self._window_positions),
        )

    def _find_best_match(self, position: str) -> str | None:
        """Find the window position with highest Jaccard similarity to the given position."""
        best_sim = -1.0
        best_pos: str | None = None
        for wp in self._window_positions:
            sim = _jaccard_similarity(position, wp)
            if sim > best_sim:
                best_sim = sim
                best_pos = wp
        return best_pos

    def _update_center(self) -> None:
        """Update center position to the one with highest associated authority."""
        if not self._window_positions:
            self._center_position = ""
            self._center_authority = 0.0
            return

        best_pos = self._window_positions[0]
        best_auth = self._position_authority.get(best_pos, 0.0)
        for pos in self._window_positions[1:]:
            auth = self._position_authority.get(pos, 0.0)
            if auth > best_auth:
                best_auth = auth
                best_pos = pos
        self._center_position = best_pos
        self._center_authority = best_auth
