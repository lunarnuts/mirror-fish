"""Coalition formation and dissolution tracking.

Detects coalition formation from mutual support signals (COALITION or AMPLIFY)
sustained across consecutive rounds. Dissolves coalitions when mutual support
lapses for a configurable number of rounds.
"""

from __future__ import annotations

import logging
from typing import Optional

from mirrorfish.engine.actions import ActionEffects
from mirrorfish.models_v2 import CoalitionState

logger = logging.getLogger(__name__)


class CoalitionTracker:
    """Tracks coalition lifecycle from mutual-support signals.

    Formation rules:
      - Mutual COALITION signals between two agents for `formation_rounds`
        consecutive rounds → form coalition.
      - Mutual AMPLIFY between two agents for `formation_rounds` consecutive
        rounds → also forms coalition.
      - Once a pair is already in a coalition together, re-formation is skipped.

    Dissolution rules:
      - After `dissolve_rounds` consecutive rounds with no mutual support
        (COALITION or AMPLIFY) between ANY pair of members in the coalition,
        the coalition is dissolved.

    Attributes:
        formation_rounds: Consecutive rounds of mutual support needed.
        dissolve_rounds: Consecutive rounds without support before dissolution.
    """

    def __init__(self, formation_rounds: int = 2, dissolve_rounds: int = 2) -> None:
        self.formation_rounds = formation_rounds
        self.dissolve_rounds = dissolve_rounds

        # frozenset({a, b}) → consecutive rounds of mutual support
        self._mutual_support_count: dict[frozenset[str], int] = {}
        # Active coalitions
        self._coalitions: list[CoalitionState] = []
        # coalition_id → consecutive rounds without mutual support among members
        self._no_support_count: dict[str, int] = {}
        # Auto-increment counter for coalition IDs
        self._next_coalition_id: int = 1

    def update_after_round(
        self, effects: ActionEffects, round_number: int
    ) -> list[CoalitionState]:
        """Process a round's effects and return current active coalitions.

        Args:
            effects: Categorized action effects for the round.
            round_number: The current round number.

        Returns:
            List of currently active CoalitionState objects.
        """
        # Step 1: Detect mutual support pairs this round
        mutual_pairs = self._detect_mutual_support(effects)

        # Step 2: Update support counters
        self._update_support_counts(mutual_pairs)

        # Step 3: Form coalitions where threshold is met
        self._form_coalitions(mutual_pairs, round_number)

        # Step 4: Check dissolution of existing coalitions
        self._check_dissolution(mutual_pairs)

        return list(self._coalitions)

    def get_coalitions(self) -> list[CoalitionState]:
        """Return current active coalitions."""
        return list(self._coalitions)

    def _detect_mutual_support(self, effects: ActionEffects) -> set[frozenset[str]]:
        """Detect pairs with mutual support this round.

        Mutual support means A signals/amplifies B AND B signals/amplifies A
        in the same round.

        Returns:
            Set of frozenset pairs representing mutual support.
        """
        # Build directed support edges: who supports whom?
        # Support = COALITION signal toward OR AMPLIFY toward
        supports: dict[str, set[str]] = {}  # agent → set of agents they support

        # COALITION signals: coalition_signals[target] = [signalers]
        for target_id, signalers in effects.coalition_signals.items():
            for signaler in signalers:
                supports.setdefault(signaler, set()).add(target_id)

        # AMPLIFY: amplifications[target] = [amplifiers]
        for target_id, amplifiers in effects.amplifications.items():
            for amplifier in amplifiers:
                supports.setdefault(amplifier, set()).add(target_id)

        # Find mutual pairs: A supports B AND B supports A (exclude self-support)
        mutual_pairs: set[frozenset[str]] = set()
        for agent_a, targets_a in supports.items():
            for target in targets_a:
                if target == agent_a:
                    continue  # Self-support is not a pair
                if target in supports and agent_a in supports[target]:
                    mutual_pairs.add(frozenset({agent_a, target}))

        return mutual_pairs

    def _update_support_counts(self, mutual_pairs: set[frozenset[str]]) -> None:
        """Update consecutive mutual support counters.

        Pairs with mutual support this round get incremented.
        Pairs without mutual support this round get reset to 0.
        """
        # Increment active pairs
        for pair in mutual_pairs:
            self._mutual_support_count[pair] = (
                self._mutual_support_count.get(pair, 0) + 1
            )

        # Reset pairs that didn't have mutual support this round
        stale_pairs = [
            p for p in self._mutual_support_count if p not in mutual_pairs
        ]
        for pair in stale_pairs:
            del self._mutual_support_count[pair]

    def _pair_already_in_coalition(self, pair: frozenset[str]) -> bool:
        """Check if both members of a pair are already in the same coalition."""
        members = list(pair)
        for coalition in self._coalitions:
            if members[0] in coalition.member_ids and members[1] in coalition.member_ids:
                return True
        return False

    def _form_coalitions(
        self, mutual_pairs: set[frozenset[str]], round_number: int
    ) -> None:
        """Form new coalitions where support threshold is met.

        When a pair reaches formation_rounds of consecutive mutual support
        and they are not already in a coalition together, either:
        - Extend an existing coalition if one member is already in one
        - Create a new coalition for the pair
        """
        for pair in mutual_pairs:
            count = self._mutual_support_count.get(pair, 0)
            if count < self.formation_rounds:
                continue

            # Skip if already in same coalition
            if self._pair_already_in_coalition(pair):
                continue

            members = list(pair)
            agent_a, agent_b = members[0], members[1]

            # Check if either agent is already in a coalition — extend it
            extended = False
            for coalition in self._coalitions:
                if agent_a in coalition.member_ids and agent_b not in coalition.member_ids:
                    coalition.member_ids.append(agent_b)
                    logger.info(
                        "Coalition %s extended: %s joined (round %d)",
                        coalition.coalition_id,
                        agent_b,
                        round_number,
                    )
                    extended = True
                    break
                elif agent_b in coalition.member_ids and agent_a not in coalition.member_ids:
                    coalition.member_ids.append(agent_a)
                    logger.info(
                        "Coalition %s extended: %s joined (round %d)",
                        coalition.coalition_id,
                        agent_a,
                        round_number,
                    )
                    extended = True
                    break

            if not extended:
                # Create new coalition
                coalition_id = f"coalition_{self._next_coalition_id}"
                self._next_coalition_id += 1
                new_coalition = CoalitionState(
                    coalition_id=coalition_id,
                    member_ids=[agent_a, agent_b],
                    formed_round=round_number,
                    strength=1.0,
                )
                self._coalitions.append(new_coalition)
                self._no_support_count[coalition_id] = 0
                logger.info(
                    "Coalition %s formed between %s and %s (round %d)",
                    coalition_id,
                    agent_a,
                    agent_b,
                    round_number,
                )

    def _check_dissolution(self, mutual_pairs: set[frozenset[str]]) -> None:
        """Check and dissolve coalitions lacking mutual support.

        A coalition has support this round if ANY pair of its members
        has mutual support. If no pair has support, increment the
        no-support counter. Dissolve when the counter reaches dissolve_rounds.
        """
        to_dissolve: list[str] = []

        for coalition in self._coalitions:
            # Check if any pair within this coalition has mutual support
            has_support = False
            members = coalition.member_ids
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pair = frozenset({members[i], members[j]})
                    if pair in mutual_pairs:
                        has_support = True
                        break
                if has_support:
                    break

            cid = coalition.coalition_id
            if has_support:
                self._no_support_count[cid] = 0
            else:
                self._no_support_count[cid] = self._no_support_count.get(cid, 0) + 1
                if self._no_support_count[cid] >= self.dissolve_rounds:
                    to_dissolve.append(cid)

        # Remove dissolved coalitions
        for cid in to_dissolve:
            self._coalitions = [
                c for c in self._coalitions if c.coalition_id != cid
            ]
            del self._no_support_count[cid]
            logger.info("Coalition %s dissolved", cid)
