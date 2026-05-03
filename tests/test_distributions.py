"""Unit tests for mirrorfish.pipeline.distributions."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mirrorfish.pipeline.distributions import (
    ArchetypeCluster,
    ConfidenceLevel,
    ConfidenceTag,
    DistributionParams,
    TraitDistribution,
)
from mirrorfish.pipeline.search import SearchResult


# --- Helpers ---


def _make_search_result(title: str = "Source") -> SearchResult:
    return SearchResult(
        query="test",
        title=title,
        url="https://example.com",
        snippet="snippet text",
        source_name="TestSource",
    )


def _make_confidence_tag(
    level: ConfidenceLevel = ConfidenceLevel.MEDIUM,
) -> ConfidenceTag:
    return ConfidenceTag(
        level=level,
        sources=[_make_search_result()],
        reasoning="Based on test data.",
    )


def _make_trait_distribution(
    name: str = "age_group",
    values: list[str] | None = None,
    weights: list[float] | None = None,
) -> TraitDistribution:
    return TraitDistribution(
        trait_name=name,
        values=values or ["18-34", "35-54", "55+"],
        weights=weights or [0.4, 0.35, 0.25],
        confidence=_make_confidence_tag(),
    )


def _make_archetype_cluster(name: str = "Young Professional") -> ArchetypeCluster:
    return ArchetypeCluster(
        name=name,
        description="College-educated, tech-employed, urban residents.",
        frequency=0.35,
        traits=[_make_trait_distribution()],
        confidence=_make_confidence_tag(ConfidenceLevel.HIGH),
    )


# --- ConfidenceLevel tests ---


class TestConfidenceLevel:
    """Tests for the ConfidenceLevel enum."""

    def test_values(self):
        assert ConfidenceLevel.HIGH.value == "high"
        assert ConfidenceLevel.MEDIUM.value == "medium"
        assert ConfidenceLevel.LOW.value == "low"

    def test_is_string_enum(self):
        assert isinstance(ConfidenceLevel.HIGH, str)


# --- ConfidenceTag tests ---


class TestConfidenceTag:
    """Tests for the ConfidenceTag model."""

    def test_construction(self):
        tag = _make_confidence_tag(ConfidenceLevel.HIGH)
        assert tag.level == ConfidenceLevel.HIGH
        assert len(tag.sources) == 1
        assert tag.reasoning == "Based on test data."

    def test_empty_sources_allowed(self):
        tag = ConfidenceTag(
            level=ConfidenceLevel.LOW,
            sources=[],
            reasoning="No sources available.",
        )
        assert tag.sources == []


# --- TraitDistribution tests ---


class TestTraitDistribution:
    """Tests for the TraitDistribution model."""

    def test_construction_valid(self):
        td = _make_trait_distribution()
        assert td.trait_name == "age_group"
        assert len(td.values) == 3
        assert len(td.weights) == 3
        assert abs(sum(td.weights) - 1.0) < 0.01

    def test_rejects_weights_not_summing_to_one(self):
        """Weights that don't sum to ~1.0 are rejected."""
        with pytest.raises(ValidationError, match="sum to ~1.0"):
            TraitDistribution(
                trait_name="bad",
                values=["a", "b"],
                weights=[0.5, 0.1],  # sum = 0.6
                confidence=_make_confidence_tag(),
            )

    def test_rejects_negative_weights(self):
        """Negative weights are rejected."""
        with pytest.raises(ValidationError, match="non-negative"):
            TraitDistribution(
                trait_name="bad",
                values=["a", "b"],
                weights=[-0.5, 1.5],  # sum = 1.0 but negative present
                confidence=_make_confidence_tag(),
            )

    def test_rejects_empty_values(self):
        """Empty values list is rejected."""
        with pytest.raises(ValidationError):
            TraitDistribution(
                trait_name="empty",
                values=[],
                weights=[],
                confidence=_make_confidence_tag(),
            )

    def test_rejects_empty_string_values(self):
        """Empty string in values list is rejected."""
        with pytest.raises(ValidationError, match="empty strings"):
            TraitDistribution(
                trait_name="bad",
                values=["ok", "  "],
                weights=[0.6, 0.4],
                confidence=_make_confidence_tag(),
            )

    def test_tolerates_slight_weight_deviation(self):
        """Weights summing to 0.99 or 1.01 are accepted."""
        td = TraitDistribution(
            trait_name="close",
            values=["a", "b", "c"],
            weights=[0.33, 0.33, 0.33],  # sum = 0.99
            confidence=_make_confidence_tag(),
        )
        assert td.weights == [0.33, 0.33, 0.33]


# --- ArchetypeCluster tests ---


class TestArchetypeCluster:
    """Tests for the ArchetypeCluster model."""

    def test_construction_valid(self):
        cluster = _make_archetype_cluster()
        assert cluster.name == "Young Professional"
        assert cluster.frequency == 0.35
        assert len(cluster.traits) == 1

    def test_rejects_frequency_above_one(self):
        """Frequency > 1.0 is rejected."""
        with pytest.raises(ValidationError):
            ArchetypeCluster(
                name="bad",
                description="desc",
                frequency=1.5,
                traits=[],
                confidence=_make_confidence_tag(),
            )

    def test_rejects_negative_frequency(self):
        """Frequency < 0.0 is rejected."""
        with pytest.raises(ValidationError):
            ArchetypeCluster(
                name="bad",
                description="desc",
                frequency=-0.1,
                traits=[],
                confidence=_make_confidence_tag(),
            )


# --- DistributionParams tests ---


class TestDistributionParams:
    """Tests for the DistributionParams model."""

    def _make_params(self) -> DistributionParams:
        return DistributionParams(
            location="Austin, TX",
            domain="public opinion",
            population_description="Adult residents of Austin metro area",
            clusters=[_make_archetype_cluster()],
            overall_confidence=_make_confidence_tag(ConfidenceLevel.MEDIUM),
            raw_sources=[_make_search_result("Census Data")],
            methodology_notes="Used Census ACS 5-year estimates.",
        )

    def test_construction_valid(self):
        params = self._make_params()
        assert params.location == "Austin, TX"
        assert params.domain == "public opinion"
        assert len(params.clusters) == 1
        assert len(params.raw_sources) == 1

    def test_to_markdown_contains_header(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "# Distribution Parameters" in md

    def test_to_markdown_contains_location(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "Austin, TX" in md

    def test_to_markdown_contains_cluster_name(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "Young Professional" in md

    def test_to_markdown_contains_frequency_percent(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "35%" in md

    def test_to_markdown_contains_trait_table(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "| Trait |" in md
        assert "age_group" in md

    def test_to_markdown_contains_sources(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "## Raw Sources" in md
        assert "Census Data" in md

    def test_to_markdown_contains_confidence(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "## Overall Confidence" in md
        assert "MEDIUM" in md

    def test_to_markdown_contains_methodology(self):
        params = self._make_params()
        md = params.to_markdown()
        assert "## Methodology" in md
        assert "Census ACS" in md

    def test_empty_clusters_still_renders(self):
        """DistributionParams with no clusters still produces valid markdown."""
        params = DistributionParams(
            location="Nowhere",
            domain="test",
            population_description="None",
            clusters=[],
            overall_confidence=_make_confidence_tag(ConfidenceLevel.LOW),
            raw_sources=[],
            methodology_notes="",
        )
        md = params.to_markdown()
        assert "# Distribution Parameters" in md
        assert "Archetype Clusters" not in md
