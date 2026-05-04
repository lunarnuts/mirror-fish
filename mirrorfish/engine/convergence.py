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

    When use_embeddings=True (default), clusters stance labels by
    semantic similarity using local embeddings (Ollama nomic-embed-text).
    Falls back to exact-string clustering if embeddings are unavailable.
    """

    def __init__(
        self,
        threshold: float = 0.35,
        stability_rounds: int = 3,
        use_embeddings: bool = True,
        embedding_threshold: float = 0.60,
    ) -> None:
        self.threshold = threshold
        self.stability_rounds = stability_rounds
        self.use_embeddings = use_embeddings
        self.embedding_threshold = embedding_threshold
        self._stable_count: int = 0

    def get_opinion_distribution(
        self,
        opinions: dict[str, object],
        stance_labels: dict[str, str] | None = None,
    ) -> dict[str, int]:
        """Group opinions by stance label or normalized position, returning cluster sizes.

        When stance_labels is provided and use_embeddings is True, attempts
        embedding-based semantic clustering first. Falls back to exact-string
        clustering if embeddings are unavailable.

        When stance_labels is provided without embeddings, clusters by exact
        label string match. Otherwise falls back to normalize_position() on
        each opinion's .position attribute.

        Args:
            opinions: Mapping of agent_id -> Opinion (must have .position attr).
            stance_labels: Optional mapping of agent_id -> semantic stance label.

        Returns:
            Dict mapping cluster key -> count of agents in that cluster.
        """
        if stance_labels and self.use_embeddings:
            from mirrorfish.engine.embeddings import get_semantic_distribution

            result = get_semantic_distribution(
                stance_labels, threshold=self.embedding_threshold
            )
            if result is not None:
                return result
            # Fall through to exact-string clustering if embeddings unavailable

        counter: Counter[str] = Counter()
        if stance_labels:
            # Cluster by semantic stance label values (exact match)
            for label in stance_labels.values():
                counter[label] += 1
        else:
            for opinion in opinions.values():
                normalized = normalize_position(opinion.position)  # type: ignore[union-attr]
                counter[normalized] += 1
        return dict(counter)

    def get_largest_cluster_fraction(
        self,
        opinions: dict[str, object],
        stance_labels: dict[str, str] | None = None,
    ) -> float:
        """Compute the fraction of agents in the largest opinion cluster.

        Returns 0.0 if there are no opinions.
        """
        if not opinions and not stance_labels:
            return 0.0
        distribution = self.get_opinion_distribution(opinions, stance_labels=stance_labels)
        total = sum(distribution.values())
        if total == 0:
            return 0.0
        return max(distribution.values()) / total

    def check_convergence(
        self,
        round_state: RoundState,
        stance_labels: dict[str, str] | None = None,
    ) -> bool:
        """Check whether convergence has been reached.

        Computes the convergence_score (largest cluster fraction) and
        mutates round_state.convergence_score as a side-effect.

        When stance_labels is explicitly passed, those are used for clustering.
        Otherwise, reads round_state.stance_labels as a convenience fallback
        (daemon path). If neither provides labels, falls back to normalize_position().

        If the score meets or exceeds the threshold, increments the
        internal stability counter. If not, resets it to zero.

        Returns True when the stability counter reaches stability_rounds.
        """
        # Resolve labels: explicit param > round_state attribute > None (fallback)
        labels = stance_labels if stance_labels is not None else round_state.stance_labels

        score = self.get_largest_cluster_fraction(
            round_state.opinions, stance_labels=labels
        )
        round_state.convergence_score = score

        if score >= self.threshold:
            self._stable_count += 1
        else:
            self._stable_count = 0

        return self._stable_count >= self.stability_rounds
