"""Tests for embedding-based semantic clustering in convergence detection."""

import pytest
from unittest.mock import patch, MagicMock
from mirrorfish.engine.embeddings import (
    cluster_by_embedding,
    get_semantic_distribution,
    _cosine_similarity,
)


class TestCosineSimlarity:
    """Unit tests for the cosine similarity function."""

    def test_identical_vectors(self):
        a = [1.0, 0.0, 0.0]
        assert _cosine_similarity(a, a) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        assert _cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert _cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector_returns_zero(self):
        a = [0.0, 0.0, 0.0]
        b = [1.0, 2.0, 3.0]
        assert _cosine_similarity(a, b) == 0.0


class TestClusterByEmbedding:
    """Tests for embedding-based clustering with mocked Ollama."""

    def _mock_embeddings(self, labels):
        """Create mock embeddings that simulate semantic similarity.
        
        We place labels in a controlled vector space:
        - Similar labels get similar vectors
        - Dissimilar labels get orthogonal vectors
        """
        # Simple scheme: map each label to a known vector
        vectors = {
            "AI will displace workers": [0.9, 0.1, 0.0, 0.0],
            "Technology eliminates jobs": [0.85, 0.15, 0.05, 0.0],
            "AI creates new opportunities": [0.0, 0.0, 0.9, 0.1],
            "Technology enables growth": [0.05, 0.0, 0.85, 0.15],
            "Regulation is needed": [0.0, 0.9, 0.0, 0.1],
            "Government must intervene": [0.05, 0.85, 0.05, 0.1],
            "Markets will self-correct": [0.1, 0.0, 0.1, 0.9],
        }
        return [vectors.get(l, [0.25, 0.25, 0.25, 0.25]) for l in labels]

    @patch("mirrorfish.engine.embeddings._get_embeddings")
    def test_clusters_similar_labels(self, mock_get):
        labels = [
            "AI will displace workers",
            "Technology eliminates jobs",
            "AI creates new opportunities",
            "Technology enables growth",
        ]
        mock_get.return_value = self._mock_embeddings(labels)

        clusters = cluster_by_embedding(labels, threshold=0.60)
        assert clusters is not None
        # Should produce 2 clusters: displacement pair + opportunity pair
        assert len(clusters) == 2
        assert len(clusters[0]) == 2
        assert len(clusters[1]) == 2

    @patch("mirrorfish.engine.embeddings._get_embeddings")
    def test_all_unique_no_merge(self, mock_get):
        labels = [
            "AI will displace workers",
            "AI creates new opportunities",
            "Regulation is needed",
            "Markets will self-correct",
        ]
        mock_get.return_value = self._mock_embeddings(labels)

        clusters = cluster_by_embedding(labels, threshold=0.80)
        # At high threshold, these distinct topics should not merge
        assert clusters is not None
        assert len(clusters) == 4

    @patch("mirrorfish.engine.embeddings._get_embeddings")
    def test_returns_none_on_failed_embeddings(self, mock_get):
        mock_get.return_value = None
        result = cluster_by_embedding(["a", "b", "c"])
        assert result is None

    def test_empty_input(self):
        result = cluster_by_embedding([])
        assert result == []

    @patch("mirrorfish.engine.embeddings._get_embeddings")
    def test_sorted_by_size_descending(self, mock_get):
        labels = [
            "AI will displace workers",
            "Technology eliminates jobs",
            "AI creates new opportunities",
            "Technology enables growth",
            "Regulation is needed",
            "Government must intervene",
            "Markets will self-correct",
        ]
        mock_get.return_value = self._mock_embeddings(labels)

        clusters = cluster_by_embedding(labels, threshold=0.60)
        assert clusters is not None
        # Verify sorted by size descending
        sizes = [len(c) for c in clusters]
        assert sizes == sorted(sizes, reverse=True)


class TestGetSemanticDistribution:
    """Tests for the distribution function used by ConvergenceDetector."""

    @patch("mirrorfish.engine.embeddings._get_embeddings")
    def test_returns_distribution_dict(self, mock_get):
        stance_labels = {
            "agent_0": "AI will displace workers",
            "agent_1": "Technology eliminates jobs",
            "agent_2": "AI creates new opportunities",
        }
        # Simulate: first two are similar, third is different
        mock_get.return_value = [
            [0.9, 0.1, 0.0],
            [0.85, 0.15, 0.0],
            [0.0, 0.1, 0.9],
        ]

        result = get_semantic_distribution(stance_labels, threshold=0.60)
        assert result is not None
        assert sum(result.values()) == 3
        # Largest cluster should be 2 (the displacement pair)
        assert max(result.values()) == 2

    @patch("mirrorfish.engine.embeddings._get_embeddings")
    def test_returns_none_on_failure(self, mock_get):
        mock_get.return_value = None
        result = get_semantic_distribution({"a": "x", "b": "y"})
        assert result is None

    def test_empty_labels(self):
        result = get_semantic_distribution({})
        assert result == {}


class TestOllamaIntegration:
    """Integration tests that call real Ollama (skipped if unavailable)."""

    @pytest.fixture(autouse=True)
    def check_ollama(self):
        """Skip if Ollama is not running."""
        try:
            import httpx
            resp = httpx.get("http://localhost:11434/api/tags", timeout=2)
            if resp.status_code != 200:
                pytest.skip("Ollama not running")
            models = [m["name"] for m in resp.json().get("models", [])]
            if not any("nomic-embed-text" in m for m in models):
                pytest.skip("nomic-embed-text model not available")
        except Exception:
            pytest.skip("Ollama not reachable")

    def test_real_embedding_clustering(self):
        """Real embeddings correctly cluster semantically similar stances."""
        labels = [
            "AI will eliminate most entry-level coding jobs",
            "Technology makes junior developer positions obsolete",
            "AI creates unprecedented opportunities for developers",
            "New technology enables massive productivity growth",
            "Government regulation needed to protect workers",
        ]
        clusters = cluster_by_embedding(labels, threshold=0.60)
        assert clusters is not None
        # Should find clusters (exact count depends on model but should be < 5)
        assert len(clusters) < 5
        # The displacement pair should cluster
        assert any(
            0 in c and 1 in c for c in clusters
        ), "Expected 'eliminate jobs' and 'positions obsolete' to cluster"

    def test_real_distribution_from_simulation_data(self):
        """Smoke test with realistic stance labels from a simulation."""
        stance_labels = {
            "big-tech": "AI crosses from demos to enterprise-critical deployment",
            "senior-eng": "AI deployment creates unsustainable technical debt bubble",
            "junior-dev": "AI displacement creates expanded opportunities",
            "educator": "Traditional developer education model becoming obsolete",
            "worker-0": "AI automation lacks union protection for workers",
            "worker-1": "Technology eliminates pathways to better jobs",
        }
        result = get_semantic_distribution(stance_labels, threshold=0.60)
        assert result is not None
        # Should have fewer clusters than labels (some merge)
        assert len(result) <= len(stance_labels)
        assert sum(result.values()) == len(stance_labels)
