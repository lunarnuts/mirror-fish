"""Confidence delta computation for agent opinion dynamics.

Implements rule-based confidence adjustments based on inter-agent
influence patterns across rounds. Confidence moves are small and
directional — they nudge agents toward stronger or weaker conviction
based on social dynamics observed in the simulation.

Rules:
- Challenged: -0.05 when another agent cites you in influences AND diverges.
- Unchallenged: +0.03 after 3 consecutive rounds without challenge.
- Adopted: +0.05 (capped) when another agent moves toward your position.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from mirrorfish.models import RoundState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHALLENGE_PENALTY: float = -0.05
UNCHALLENGED_BONUS: float = 0.03
ADOPTION_BONUS: float = 0.05
UNCHALLENGED_THRESHOLD: int = 3


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ConfidenceDelta:
    """A recommended confidence adjustment for one agent in one round.

    Attributes:
        agent_id: The agent whose confidence should be adjusted.
        delta: Signed float adjustment (negative = less confident).
        reason: Human-readable explanation of the delta cause.
    """

    agent_id: str
    delta: float
    reason: str


# ---------------------------------------------------------------------------
# Position comparison helpers
# ---------------------------------------------------------------------------


def _normalize_for_comparison(position: str) -> str:
    """Lightweight normalization for divergence checking.

    Uses lowercase + strip only — avoids the heavier normalize_position
    from convergence.py which removes stop words and lemmatizes, making
    it too lossy for detecting genuine position differences.
    """
    return position.lower().strip()


def _positions_diverge(pos_a: str, pos_b: str) -> bool:
    """Return True if two positions are meaningfully different."""
    return _normalize_for_comparison(pos_a) != _normalize_for_comparison(pos_b)


def _positions_align(pos_a: str, pos_b: str) -> bool:
    """Return True if two positions are effectively the same."""
    return _normalize_for_comparison(pos_a) == _normalize_for_comparison(pos_b)


# ---------------------------------------------------------------------------
# ConfidenceTracker
# ---------------------------------------------------------------------------


class ConfidenceTracker:
    """Computes per-agent confidence deltas from round history and influences.

    The tracker is stateless — all history is passed in on each call.
    This keeps it simple to test and free of hidden state accumulation bugs.
    """

    def compute_deltas(
        self,
        round_states: list[RoundState],
        influences_history: list[dict[str, list[str]]],
        current_round: int,
    ) -> dict[str, ConfidenceDelta]:
        """Compute confidence adjustments for all agents in the current round.

        Args:
            round_states: Ordered list of RoundState snapshots (round 0 … N).
            influences_history: Per-round mapping of agent_id → list of
                agent IDs they cited as influences. Index i corresponds to
                round i. May be shorter than round_states if early rounds
                have no influence data.
            current_round: The round number to compute deltas for (0-indexed).

        Returns:
            Dict mapping agent_id → ConfidenceDelta for agents that have
            a non-zero adjustment. Agents with no change are omitted.
        """
        if not round_states or current_round < 0:
            return {}

        # Get the current round state
        current_state = None
        for rs in round_states:
            if rs.round_number == current_round:
                current_state = rs
                break

        if current_state is None or not current_state.opinions:
            return {}

        # Get current round's influences (may not exist)
        current_influences: dict[str, list[str]] = {}
        if current_round < len(influences_history):
            current_influences = influences_history[current_round]

        # All agent IDs present in the current round
        agent_ids = set(current_state.opinions.keys())

        # Compute individual components
        challenges = self._detect_challenges(current_state, current_influences, agent_ids)
        unchallenged = self._detect_unchallenged(
            round_states, influences_history, current_round, agent_ids
        )
        adoptions = self._detect_adoption(
            round_states, influences_history, current_round, agent_ids
        )

        # Merge deltas per agent
        results: dict[str, ConfidenceDelta] = {}
        for agent_id in agent_ids:
            total_delta = 0.0
            reasons: list[str] = []

            # Challenge component
            challenge_count = challenges.get(agent_id, 0)
            if challenge_count > 0:
                challenge_delta = CHALLENGE_PENALTY * challenge_count
                total_delta += challenge_delta
                reasons.append(f"challenged {challenge_count}x ({challenge_delta:+.2f})")

            # Unchallenged component
            if agent_id in unchallenged:
                total_delta += UNCHALLENGED_BONUS
                reasons.append(f"unchallenged 3+ rounds ({UNCHALLENGED_BONUS:+.2f})")

            # Adoption component (already capped)
            adoption_delta = adoptions.get(agent_id, 0.0)
            if adoption_delta > 0:
                total_delta += adoption_delta
                reasons.append(f"adopted ({adoption_delta:+.2f})")

            if reasons:
                results[agent_id] = ConfidenceDelta(
                    agent_id=agent_id,
                    delta=round(total_delta, 4),
                    reason="; ".join(reasons),
                )

        return results

    def _detect_challenges(
        self,
        current_state: RoundState,
        current_influences: dict[str, list[str]],
        agent_ids: set[str],
    ) -> dict[str, int]:
        """Count challenges per agent in the current round.

        Agent B challenges agent A when:
        1. B lists A in their influences, AND
        2. B's position diverges from A's position.

        Returns:
            Dict mapping agent_id → number of challenges received.
        """
        challenge_counts: dict[str, int] = {}

        for challenger_id, influenced_by in current_influences.items():
            if challenger_id not in agent_ids:
                # Unknown challenger — skip silently
                logger.warning(
                    "Influence parsing mismatch: unknown agent ID %r in influences",
                    challenger_id,
                )
                continue

            challenger_opinion = current_state.opinions.get(challenger_id)
            if challenger_opinion is None:
                continue

            for target_id in influenced_by:
                if target_id not in agent_ids:
                    # Unknown target — skip silently
                    continue

                target_opinion = current_state.opinions.get(target_id)
                if target_opinion is None:
                    continue

                # Only a challenge if positions actually diverge
                if _positions_diverge(challenger_opinion.position, target_opinion.position):
                    challenge_counts[target_id] = challenge_counts.get(target_id, 0) + 1

        return challenge_counts

    def _detect_unchallenged(
        self,
        round_states: list[RoundState],
        influences_history: list[dict[str, list[str]]],
        current_round: int,
        agent_ids: set[str],
    ) -> set[str]:
        """Find agents unchallenged for 3+ consecutive rounds up to current.

        Returns:
            Set of agent IDs that qualify for the unchallenged bonus.
        """
        unchallenged_agents: set[str] = set()

        for agent_id in agent_ids:
            consecutive_unchallenged = 0

            # Walk backwards from current round
            for r in range(current_round, -1, -1):
                # Get round state for this round
                r_state = None
                for rs in round_states:
                    if rs.round_number == r:
                        r_state = rs
                        break

                if r_state is None:
                    break

                # Get influences for this round
                r_influences: dict[str, list[str]] = {}
                if r < len(influences_history):
                    r_influences = influences_history[r]

                # Check if agent was challenged this round
                was_challenged = False
                for challenger_id, influenced_by in r_influences.items():
                    if challenger_id not in (r_state.opinions or {}):
                        continue
                    if agent_id in influenced_by:
                        challenger_opinion = r_state.opinions.get(challenger_id)
                        target_opinion = r_state.opinions.get(agent_id)
                        if challenger_opinion and target_opinion:
                            if _positions_diverge(
                                challenger_opinion.position, target_opinion.position
                            ):
                                was_challenged = True
                                break

                if was_challenged:
                    break
                else:
                    consecutive_unchallenged += 1

            if consecutive_unchallenged >= UNCHALLENGED_THRESHOLD:
                unchallenged_agents.add(agent_id)

        return unchallenged_agents

    def _detect_adoption(
        self,
        round_states: list[RoundState],
        influences_history: list[dict[str, list[str]]],
        current_round: int,
        agent_ids: set[str],
    ) -> dict[str, float]:
        """Detect adoption events and return capped bonus per agent.

        Agent B adopts agent A's position when:
        1. B lists A in influences for the current round, AND
        2. B's current position aligns with A's current position, AND
        3. B's previous position did NOT align with A's previous position.

        The adoption bonus per agent is capped at ADOPTION_BONUS per round.

        Returns:
            Dict mapping agent_id → adoption bonus (0.0 to ADOPTION_BONUS).
        """
        if current_round < 1:
            # Need a previous round to detect position change
            return {}

        # Find previous round state
        prev_state = None
        for rs in round_states:
            if rs.round_number == current_round - 1:
                prev_state = rs
                break

        if prev_state is None:
            return {}

        # Find current round state
        current_state = None
        for rs in round_states:
            if rs.round_number == current_round:
                current_state = rs
                break

        if current_state is None:
            return {}

        # Get current round influences
        current_influences: dict[str, list[str]] = {}
        if current_round < len(influences_history):
            current_influences = influences_history[current_round]

        adoption_counts: dict[str, int] = {}

        for adopter_id, influenced_by in current_influences.items():
            if adopter_id not in agent_ids:
                continue

            adopter_current = current_state.opinions.get(adopter_id)
            adopter_prev = prev_state.opinions.get(adopter_id)

            if adopter_current is None:
                continue

            for target_id in influenced_by:
                if target_id not in agent_ids:
                    continue
                if target_id == adopter_id:
                    continue  # Can't adopt yourself

                target_current = current_state.opinions.get(target_id)
                target_prev = prev_state.opinions.get(target_id)

                if target_current is None:
                    continue

                # Check alignment: B now aligns with A
                now_aligned = _positions_align(
                    adopter_current.position, target_current.position
                )

                # Check previous: B did NOT align with A before
                was_aligned = False
                if adopter_prev and target_prev:
                    was_aligned = _positions_align(
                        adopter_prev.position, target_prev.position
                    )

                if now_aligned and not was_aligned:
                    adoption_counts[target_id] = adoption_counts.get(target_id, 0) + 1

        # Cap at ADOPTION_BONUS per agent
        return {
            agent_id: min(count * ADOPTION_BONUS, ADOPTION_BONUS)
            for agent_id, count in adoption_counts.items()
        }
