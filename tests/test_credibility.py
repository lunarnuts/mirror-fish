"""Unit tests for mirrorfish.pipeline.credibility."""

from __future__ import annotations

import pytest

from mirrorfish.pipeline.credibility import (
    ConfidenceLevel,
    ConfidenceTag,
    CredibilityProtocol,
)
from mirrorfish.pipeline.search import SearchResult


# --- Helpers ---


def _make_search_result(title: str = "Source", source_name: str = "TestSource") -> SearchResult:
    return SearchResult(
        query="test query",
        title=title,
        url="https://example.com/result",
        snippet="Some relevant snippet text.",
        source_name=source_name,
    )


def _make_tag(
    level: ConfidenceLevel,
    num_sources: int = 0,
    reasoning: str = "test reasoning",
) -> ConfidenceTag:
    """Helper to create a ConfidenceTag with a specified number of sources."""
    sources = [_make_search_result(f"Source {i}") for i in range(num_sources)]
    return ConfidenceTag(level=level, sources=sources, reasoning=reasoning)


# --- ConfidenceLevel enum tests ---


class TestConfidenceLevel:
    """Tests for the canonical ConfidenceLevel enum."""

    def test_high_value(self):
        assert ConfidenceLevel.HIGH.value == "high"

    def test_medium_value(self):
        assert ConfidenceLevel.MEDIUM.value == "medium"

    def test_low_value(self):
        assert ConfidenceLevel.LOW.value == "low"

    def test_is_string_enum(self):
        """ConfidenceLevel members are also strings."""
        assert isinstance(ConfidenceLevel.HIGH, str)
        assert ConfidenceLevel.HIGH == "high"


# --- ConfidenceTag model tests ---


class TestConfidenceTag:
    """Tests for the ConfidenceTag Pydantic model."""

    def test_construction_with_sources(self):
        tag = _make_tag(ConfidenceLevel.HIGH, num_sources=2)
        assert tag.level == ConfidenceLevel.HIGH
        assert len(tag.sources) == 2
        assert tag.reasoning == "test reasoning"

    def test_empty_sources_allowed(self):
        tag = ConfidenceTag(
            level=ConfidenceLevel.LOW,
            sources=[],
            reasoning="No sources.",
        )
        assert tag.sources == []


# --- CredibilityProtocol.tag_confidence tests ---


class TestTagConfidence:
    """Tests for CredibilityProtocol.tag_confidence()."""

    def setup_method(self):
        self.protocol = CredibilityProtocol()

    def test_two_sources_gives_high(self):
        """2+ sources mentioning the claim → HIGH confidence."""
        sources = [
            _make_search_result("Census Data", "Census Bureau"),
            _make_search_result("Population Stats", "StatCounter"),
        ]
        tag = self.protocol.tag_confidence("Austin has 1M people", sources)
        assert tag.level == ConfidenceLevel.HIGH
        assert len(tag.sources) == 2

    def test_three_sources_gives_high(self):
        """3 sources also yields HIGH (not just exactly 2)."""
        sources = [
            _make_search_result(f"Source {i}") for i in range(3)
        ]
        tag = self.protocol.tag_confidence("claim", sources)
        assert tag.level == ConfidenceLevel.HIGH

    def test_one_source_gives_medium(self):
        """1 source → MEDIUM confidence."""
        sources = [_make_search_result("Only Source")]
        tag = self.protocol.tag_confidence("Austin median age is 34", sources)
        assert tag.level == ConfidenceLevel.MEDIUM
        assert len(tag.sources) == 1

    def test_zero_sources_gives_low(self):
        """0 sources (LLM-estimated) → LOW confidence."""
        tag = self.protocol.tag_confidence("Some inferred claim", [])
        assert tag.level == ConfidenceLevel.LOW
        assert len(tag.sources) == 0

    def test_reasoning_populated_for_high(self):
        """HIGH tag reasoning mentions dual-source corroboration."""
        sources = [_make_search_result(f"S{i}") for i in range(2)]
        tag = self.protocol.tag_confidence("claim", sources)
        assert "corroboration" in tag.reasoning.lower()

    def test_reasoning_populated_for_low(self):
        """LOW tag reasoning mentions LLM-estimated."""
        tag = self.protocol.tag_confidence("claim", [])
        assert "llm-estimated" in tag.reasoning.lower()

    def test_empty_claim_string(self):
        """Empty claim string still produces a valid tag."""
        tag = self.protocol.tag_confidence("", [])
        assert tag.level == ConfidenceLevel.LOW

    def test_sources_preserved_in_tag(self):
        """The exact sources passed in are preserved in the returned tag."""
        sources = [_make_search_result("Specific Source")]
        tag = self.protocol.tag_confidence("claim", sources)
        assert tag.sources[0].title == "Specific Source"


# --- CredibilityProtocol.require_dual_source tests ---


class TestRequireDualSource:
    """Tests for CredibilityProtocol.require_dual_source()."""

    def setup_method(self):
        self.protocol = CredibilityProtocol()

    def test_all_high_with_dual_sources_returns_true(self):
        """All HIGH-tagged items have 2+ sources → True."""
        tags = [
            _make_tag(ConfidenceLevel.HIGH, num_sources=2),
            _make_tag(ConfidenceLevel.HIGH, num_sources=3),
        ]
        assert self.protocol.require_dual_source(tags) is True

    def test_high_with_single_source_returns_false(self):
        """A HIGH tag with only 1 source is a data integrity violation → False."""
        tags = [
            _make_tag(ConfidenceLevel.HIGH, num_sources=2),
            _make_tag(ConfidenceLevel.HIGH, num_sources=1),  # violation!
        ]
        assert self.protocol.require_dual_source(tags) is False

    def test_high_with_zero_sources_returns_false(self):
        """A HIGH tag with 0 sources is also a violation → False."""
        tags = [_make_tag(ConfidenceLevel.HIGH, num_sources=0)]
        assert self.protocol.require_dual_source(tags) is False

    def test_medium_and_low_tags_ignored(self):
        """MEDIUM and LOW tags don't need dual sources — only HIGH is checked."""
        tags = [
            _make_tag(ConfidenceLevel.MEDIUM, num_sources=1),
            _make_tag(ConfidenceLevel.LOW, num_sources=0),
        ]
        assert self.protocol.require_dual_source(tags) is True

    def test_mixed_levels_high_valid(self):
        """Mix of levels where all HIGHs are valid → True."""
        tags = [
            _make_tag(ConfidenceLevel.HIGH, num_sources=2),
            _make_tag(ConfidenceLevel.MEDIUM, num_sources=1),
            _make_tag(ConfidenceLevel.LOW, num_sources=0),
        ]
        assert self.protocol.require_dual_source(tags) is True

    def test_empty_tags_returns_true(self):
        """Empty list has no HIGH tags to violate → True."""
        assert self.protocol.require_dual_source([]) is True


# --- CredibilityProtocol.assess_overall tests ---


class TestAssessOverall:
    """Tests for CredibilityProtocol.assess_overall()."""

    def setup_method(self):
        self.protocol = CredibilityProtocol()

    def test_all_high_returns_high(self):
        """All HIGH tags → overall HIGH."""
        tags = [
            _make_tag(ConfidenceLevel.HIGH, num_sources=2),
            _make_tag(ConfidenceLevel.HIGH, num_sources=3),
        ]
        assert self.protocol.assess_overall(tags) == ConfidenceLevel.HIGH

    def test_mixed_returns_minimum(self):
        """HIGH + MEDIUM → overall MEDIUM."""
        tags = [
            _make_tag(ConfidenceLevel.HIGH, num_sources=2),
            _make_tag(ConfidenceLevel.MEDIUM, num_sources=1),
        ]
        assert self.protocol.assess_overall(tags) == ConfidenceLevel.MEDIUM

    def test_any_low_returns_low(self):
        """If any tag is LOW, overall is LOW."""
        tags = [
            _make_tag(ConfidenceLevel.HIGH, num_sources=2),
            _make_tag(ConfidenceLevel.MEDIUM, num_sources=1),
            _make_tag(ConfidenceLevel.LOW, num_sources=0),
        ]
        assert self.protocol.assess_overall(tags) == ConfidenceLevel.LOW

    def test_single_tag_returns_its_level(self):
        """Single tag → overall is that tag's level."""
        tag = _make_tag(ConfidenceLevel.MEDIUM, num_sources=1)
        assert self.protocol.assess_overall([tag]) == ConfidenceLevel.MEDIUM

    def test_empty_tags_returns_low(self):
        """Empty list → LOW (no evidence = low confidence)."""
        assert self.protocol.assess_overall([]) == ConfidenceLevel.LOW

    def test_all_low_returns_low(self):
        """All LOW tags → overall LOW."""
        tags = [
            _make_tag(ConfidenceLevel.LOW, num_sources=0),
            _make_tag(ConfidenceLevel.LOW, num_sources=0),
        ]
        assert self.protocol.assess_overall(tags) == ConfidenceLevel.LOW
