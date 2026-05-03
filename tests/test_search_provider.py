"""Unit tests for mirrorfish.pipeline.search."""

from __future__ import annotations

import json

import pytest

from mirrorfish.pipeline.search import MockSearchProvider, SearchProvider, SearchResult


# --- SearchResult tests ---


class TestSearchResult:
    """Tests for the SearchResult Pydantic model."""

    def test_construction_all_fields(self):
        """SearchResult can be constructed with all required fields."""
        result = SearchResult(
            query="test query",
            title="Test Title",
            url="https://example.com",
            snippet="A test snippet.",
            source_name="TestSource",
        )
        assert result.query == "test query"
        assert result.title == "Test Title"
        assert result.url == "https://example.com"
        assert result.snippet == "A test snippet."
        assert result.source_name == "TestSource"

    def test_json_round_trip(self):
        """SearchResult survives JSON serialization and deserialization."""
        original = SearchResult(
            query="demographics Austin TX",
            title="Austin Demographics",
            url="https://census.gov/austin",
            snippet="Population data for Austin.",
            source_name="US Census",
        )
        json_str = original.model_dump_json()
        restored = SearchResult.model_validate_json(json_str)
        assert restored == original

    def test_dict_round_trip(self):
        """SearchResult round-trips through dict representation."""
        original = SearchResult(
            query="q",
            title="t",
            url="http://x.com",
            snippet="s",
            source_name="src",
        )
        data = original.model_dump()
        assert isinstance(data, dict)
        restored = SearchResult.model_validate(data)
        assert restored == original


# --- MockSearchProvider tests ---


class TestMockSearchProvider:
    """Tests for the MockSearchProvider."""

    @pytest.mark.asyncio
    async def test_returns_default_fixtures(self):
        """MockSearchProvider returns default Austin TX fixtures when no results configured."""
        provider = MockSearchProvider()
        results = await provider.search("anything")
        assert len(results) == 3
        assert all(isinstance(r, SearchResult) for r in results)
        assert results[0].source_name == "Census Explorer"

    @pytest.mark.asyncio
    async def test_returns_custom_results(self):
        """MockSearchProvider returns configured custom results."""
        custom = [
            SearchResult(
                query="custom",
                title="Custom Result",
                url="https://custom.com",
                snippet="Custom snippet.",
                source_name="CustomSource",
            )
        ]
        provider = MockSearchProvider(results=custom)
        results = await provider.search("anything")
        assert len(results) == 1
        assert results[0].title == "Custom Result"

    @pytest.mark.asyncio
    async def test_respects_num_results(self):
        """MockSearchProvider caps results at num_results."""
        provider = MockSearchProvider()
        results = await provider.search("q", num_results=2)
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_empty_results(self):
        """MockSearchProvider with empty list returns empty list."""
        provider = MockSearchProvider(results=[])
        results = await provider.search("q")
        assert results == []

    def test_is_search_provider(self):
        """MockSearchProvider is an instance of SearchProvider ABC."""
        provider = MockSearchProvider()
        assert isinstance(provider, SearchProvider)
