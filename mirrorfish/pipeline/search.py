"""Search provider abstraction for the research agent pipeline."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SearchResult model
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """A single search result returned by a SearchProvider."""

    query: str
    title: str
    url: str
    snippet: str
    source_name: str


# ---------------------------------------------------------------------------
# SearchProvider ABC
# ---------------------------------------------------------------------------


class SearchProvider(ABC):
    """Abstract base class for web search providers.

    Mirrors the LLMProvider pattern (ABC with one async method).
    """

    @abstractmethod
    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Execute a search query and return results.

        Args:
            query: The search query string.
            num_results: Maximum number of results to return.

        Returns:
            List of SearchResult objects.
        """
        ...


# ---------------------------------------------------------------------------
# MockSearchProvider (for testing and development)
# ---------------------------------------------------------------------------


# Default fixture results — Austin TX demographic data
_DEFAULT_FIXTURES: list[SearchResult] = [
    SearchResult(
        query="Austin TX demographics",
        title="Austin Demographics 2024 - Population Statistics",
        url="https://example.com/austin-demographics",
        snippet="Austin, TX has a population of approximately 1.02 million. "
        "The median age is 34.4 years. The city is 48.3% White, "
        "33.9% Hispanic, 7.8% Black, and 7.6% Asian.",
        source_name="Census Explorer",
    ),
    SearchResult(
        query="Austin TX demographics",
        title="Austin Economic Profile - Income and Employment",
        url="https://example.com/austin-economy",
        snippet="Median household income in Austin is $85,368. "
        "The unemployment rate is 3.1%. Major employers include "
        "Dell, Apple, Tesla, and the University of Texas.",
        source_name="Bureau of Labor Statistics",
    ),
    SearchResult(
        query="Austin TX demographics",
        title="Austin Political Landscape - Voting Patterns",
        url="https://example.com/austin-politics",
        snippet="Travis County (Austin) voted 71.4% Democratic in 2020. "
        "The city has shifted significantly left since 2000, though "
        "surrounding suburbs remain competitive.",
        source_name="Texas Election Data",
    ),
]


class MockSearchProvider(SearchProvider):
    """Mock search provider that returns configurable fixture results.

    If no custom results are provided, returns default Austin TX
    demographic fixtures for any query.
    """

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self._results = results if results is not None else _DEFAULT_FIXTURES

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Return configured fixture results, capped at num_results.

        Logs at INFO level to match slice observability requirements.
        """
        logger.info("MockSearchProvider: search query=%r num_results=%d", query, num_results)
        return self._results[:num_results]
