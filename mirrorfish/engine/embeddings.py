"""Embedding-based semantic clustering for stance labels.

Uses a local Ollama embedding model (nomic-embed-text) to compute cosine
similarity between stance labels and cluster them via greedy agglomerative
merge. Falls back gracefully to exact-string clustering if Ollama is
unavailable.

Zero external dependencies beyond httpx (already in the project).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Default configuration
OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_THRESHOLD = 0.60
REQUEST_TIMEOUT = 15.0  # seconds


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _get_embeddings(texts: list[str]) -> list[list[float]] | None:
    """Fetch embeddings from local Ollama instance.

    Returns None if Ollama is unavailable or the request fails.
    This makes the feature a soft dependency — simulation continues
    with exact-string clustering if embeddings aren't available.
    """
    try:
        import httpx
    except ImportError:
        logger.debug("httpx not available for embedding requests")
        return None

    try:
        resp = httpx.post(
            OLLAMA_URL,
            json={"model": EMBEDDING_MODEL, "input": texts},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings")
        if embeddings and len(embeddings) == len(texts):
            return embeddings
        logger.warning(
            "Ollama returned %d embeddings for %d inputs",
            len(embeddings) if embeddings else 0,
            len(texts),
        )
        return None
    except Exception as exc:
        logger.debug("Embedding request failed (falling back to string clustering): %s", exc)
        return None


def cluster_by_embedding(
    labels: list[str],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[list[int]]:
    """Cluster stance labels by semantic embedding similarity.

    Uses greedy agglomerative clustering with average-linkage:
    for each unassigned label, compute average cosine similarity
    to all members of the growing cluster. Merge if above threshold.

    Args:
        labels: List of stance label strings to cluster.
        threshold: Cosine similarity threshold for merging (0-1).
            0.60 gives human-intuitive "same camp" groupings.
            0.70+ requires near-paraphrase similarity.

    Returns:
        List of clusters, where each cluster is a list of indices
        into the original labels list. Sorted by cluster size descending.
        Returns None if embeddings are unavailable (caller should fallback).
    """
    if not labels:
        return []

    embeddings = _get_embeddings(labels)
    if embeddings is None:
        return None  # type: ignore[return-value]

    clusters: list[list[int]] = []
    assigned: set[int] = set()

    for i in range(len(labels)):
        if i in assigned:
            continue
        cluster = [i]
        assigned.add(i)

        for j in range(i + 1, len(labels)):
            if j in assigned:
                continue
            # Average-linkage: mean similarity to all cluster members
            avg_sim = sum(
                _cosine_similarity(embeddings[j], embeddings[m])
                for m in cluster
            ) / len(cluster)
            if avg_sim >= threshold:
                cluster.append(j)
                assigned.add(j)

        clusters.append(cluster)

    # Sort by size descending for convergence scoring
    clusters.sort(key=len, reverse=True)
    return clusters


def get_semantic_distribution(
    stance_labels: dict[str, str],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, int] | None:
    """Compute opinion distribution using embedding-based clustering.

    Returns a dict mapping representative label -> cluster size,
    compatible with ConvergenceDetector.get_opinion_distribution() format.

    Returns None if embeddings are unavailable (caller should fallback
    to exact-string clustering).
    """
    if not stance_labels:
        return {}

    agents = list(stance_labels.keys())
    labels = [stance_labels[a] for a in agents]

    clusters = cluster_by_embedding(labels, threshold=threshold)
    if clusters is None:
        return None

    # Use the first label in each cluster as the representative key
    distribution: dict[str, int] = {}
    for cluster in clusters:
        representative = labels[cluster[0]]
        distribution[representative] = len(cluster)

    return distribution
