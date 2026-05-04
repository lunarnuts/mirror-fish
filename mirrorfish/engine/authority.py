"""Authority management with dynamic credibility updates.

Manages per-agent credibility state. Initializes from persona base_authority
values, then updates dynamic_credibility each round based on ActionEffects.

Formula:
    effective_authority = base_authority * 0.4 + dynamic_credibility * 0.6
"""

from __future__ import annotations

import logging

from mirrorfish.engine.actions import ActionEffects
from mirrorfish.models_v2 import AuthorityState, CredibilityScore

logger = logging.getLogger(__name__)


class AuthorityManager:
    """Manages per-agent authority/credibility state across rounds.

    Tracks base_authority (static, from persona config) and dynamic_credibility
    (updated each round). Produces effective_authority via weighted blend.

    Args:
        amplify_boost: Credibility delta per amplification received.
        counter_penalty: Credibility delta per counter received (applied as negative).
        silence_decay: Credibility delta per consecutive silent round.
        consistency_bonus: Credibility bonus when agent's position matches previous round.
    """

    BASE_WEIGHT = 0.4
    DYNAMIC_WEIGHT = 0.6
    INITIAL_DYNAMIC_CREDIBILITY = 0.5

    def __init__(
        self,
        amplify_boost: float = 0.05,
        counter_penalty: float = 0.05,
        silence_decay: float = 0.02,
        consistency_bonus: float = 0.03,
    ) -> None:
        self._amplify_boost = amplify_boost
        self._counter_penalty = counter_penalty
        self._silence_decay = silence_decay
        self._consistency_bonus = consistency_bonus

        self._states: dict[str, AuthorityState] = {}
        self._last_positions: dict[str, str] = {}

    def _compute_effective(self, base: float, dynamic: float) -> float:
        """Compute effective authority from base and dynamic components."""
        return base * self.BASE_WEIGHT + dynamic * self.DYNAMIC_WEIGHT

    def initialize(self, agent_configs: dict[str, float]) -> None:
        """Initialize authority state for all agents.

        Args:
            agent_configs: Mapping of agent_id → base_authority value.
        """
        for agent_id, base_authority in agent_configs.items():
            dynamic = self.INITIAL_DYNAMIC_CREDIBILITY
            effective = self._compute_effective(base_authority, dynamic)
            self._states[agent_id] = AuthorityState(
                agent_id=agent_id,
                credibility=CredibilityScore(
                    base_authority=base_authority,
                    dynamic_credibility=dynamic,
                    effective_authority=effective,
                ),
                consecutive_silence=0,
                amplification_count=0,
                counter_count=0,
            )
            logger.debug(
                "Initialized agent %s: base=%.3f, effective=%.3f",
                agent_id,
                base_authority,
                effective,
            )

    def update_after_round(
        self,
        effects: ActionEffects,
        agent_positions: dict[str, str],
    ) -> None:
        """Update credibility for all agents after a round.

        Applies amplification boosts, counter penalties, silence decay,
        and consistency bonuses. Clamps dynamic_credibility to [0.0, 1.0].

        Args:
            effects: Categorized action effects from the round.
            agent_positions: Mapping of agent_id → public_statement this round.
        """
        for agent_id, state in self._states.items():
            cred = state.credibility
            dynamic = cred.dynamic_credibility

            # Amplification boosts
            amplifiers = effects.amplifications.get(agent_id, [])
            if amplifiers:
                boost = len(amplifiers) * self._amplify_boost
                dynamic += boost
                logger.debug(
                    "Agent %s: +%.3f from %d amplification(s)",
                    agent_id,
                    boost,
                    len(amplifiers),
                )

            # Counter penalties
            counters = effects.counters.get(agent_id, [])
            if counters:
                penalty = len(counters) * self._counter_penalty
                dynamic -= penalty
                logger.debug(
                    "Agent %s: -%.3f from %d counter(s)",
                    agent_id,
                    penalty,
                    len(counters),
                )

            # Silence decay
            if agent_id in effects.silent_agents:
                state.consecutive_silence += 1
                decay = self._silence_decay * state.consecutive_silence
                dynamic -= decay
                logger.debug(
                    "Agent %s: -%.3f silence decay (consecutive=%d)",
                    agent_id,
                    decay,
                    state.consecutive_silence,
                )
            else:
                if state.consecutive_silence > 0:
                    logger.debug(
                        "Agent %s: silence streak reset (was %d)",
                        agent_id,
                        state.consecutive_silence,
                    )
                state.consecutive_silence = 0

            # Consistency bonus
            current_position = agent_positions.get(agent_id, "")
            last_position = self._last_positions.get(agent_id, "")
            if current_position and last_position and current_position == last_position:
                dynamic += self._consistency_bonus
                logger.debug(
                    "Agent %s: +%.3f consistency bonus",
                    agent_id,
                    self._consistency_bonus,
                )

            # Clamp dynamic_credibility to [0.0, 1.0]
            dynamic = max(0.0, min(1.0, dynamic))

            # Update counts
            state.amplification_count += len(amplifiers)
            state.counter_count += len(counters)

            # Recompute effective authority
            effective = self._compute_effective(cred.base_authority, dynamic)

            # Write back updated credibility
            state.credibility = CredibilityScore(
                base_authority=cred.base_authority,
                dynamic_credibility=dynamic,
                effective_authority=effective,
            )

        # Update last positions for consistency tracking
        for agent_id, position in agent_positions.items():
            if position:  # Only track non-empty positions
                self._last_positions[agent_id] = position

    def get_state(self, agent_id: str) -> AuthorityState | None:
        """Get the authority state for a specific agent.

        Args:
            agent_id: The agent to query.

        Returns:
            AuthorityState if found, None otherwise.
        """
        return self._states.get(agent_id)

    def get_states(self) -> dict[str, AuthorityState]:
        """Get all agent authority states.

        Returns:
            Copy of the internal states dictionary.
        """
        return dict(self._states)
