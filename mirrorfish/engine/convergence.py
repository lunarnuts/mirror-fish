"""Convergence detection for opinion simulation.

Detects when agents have reached a stable consensus by tracking
the largest opinion cluster fraction across consecutive rounds.
"""

from __future__ import annotations

import re
from collections import Counter

from mirrorfish.models import RoundState


# Patterns for normalizing opinion positions
_AGENT_REF_RE = re.compile(r"\bagent\s+\w+\b", re.IGNORECASE)
_ROUND_REF_RE = re.compile(r"\bin\s+round\s+\d+\b", re.IGNORECASE)


def normalize_position(position: str) -> str:
    """Normalize a free-text opinion position for clustering.

    Steps:
    1. Lowercase
    2. Strip 'Agent X' references
    3. Strip 'in round N' references
    4. Collapse whitespace and strip
    5. Truncate to 50 characters
    """
    text = position.lower()
    text = _AGENT_REF_RE.sub("", text)
    text = _ROUND_REF_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:50]


class ConvergenceDetector:
    """Tracks opinion convergence across simulation rounds.

    Stateful: maintains a count of consecutive rounds where the
    largest opinion cluster exceeds the threshold fraction.
    Convergence is declared when this count reaches stability_rounds.
    """

    def __init__(
        self,
        threshold: float = 0.35,
        stability_rounds: int = 3,
    ) -> None:
        self.threshold = threshold
        self.stability_rounds = stability_rounds
        self._stable_count: int = 0

    def get_opinion_distribution(
        self, opinions: dict[str, object]
    ) -> dict[str, int]:
        """Group opinions by normalized position, returning cluster sizes.

        Args:
            opinions: Mapping of agent_id -> Opinion (must have .position attr).

        Returns:
            Dict mapping normalized position -> count of agents holding it.
        """
        counter: Counter[str] = Counter()
        for opinion in opinions.values():
            normalized = normalize_position(opinion.position)  # type: ignore[union-attr]
            counter[normalized] += 1
        return dict(counter)

    def get_largest_cluster_fraction(
        self, opinions: dict[str, object]
    ) -> float:
        """Compute the fraction of agents in the largest opinion cluster.

        Returns 0.0 if there are no opinions.
        """
        if not opinions:
            return 0.0
        distribution = self.get_opinion_distribution(opinions)
        total = sum(distribution.values())
        if total == 0:
            return 0.0
        return max(distribution.values()) / total

    def check_convergence(self, round_state: RoundState) -> bool:
        """Check whether convergence has been reached.

        Computes the convergence_score (largest cluster fraction) and
        mutates round_state.convergence_score as a side-effect.

        If the score meets or exceeds the threshold, increments the
        internal stability counter. If not, resets it to zero.

        Returns True when the stability counter reaches stability_rounds.
        """
        score = self.get_largest_cluster_fraction(round_state.opinions)
        round_state.convergence_score = score

        if score >= self.threshold:
            self._stable_count += 1
        else:
            self._stable_count = 0

        return self._stable_count >= self.stability_rounds
