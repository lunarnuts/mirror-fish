"""Real web search providers for the research pipeline.

Priority:
1. BraveSearchProvider — if BRAVE_API_KEY is set
2. DuckDuckGoSearchProvider — free, no key required, real-time results
3. LLMSearchProvider — fallback using LLM training knowledge (stale data)
"""

from __future__ import annotations

import logging
import os

from mirrorfish.pipeline.search import SearchProvider, SearchResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DuckDuckGo Search (free, no API key, real-time)
# ---------------------------------------------------------------------------


class DuckDuckGoSearchProvider(SearchProvider):
    """Web search via DuckDuckGo — free, no API key, live results.

    Uses the duckduckgo-search library for real-time web search.
    Returns current results (not cached training data).
    """

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Execute a live web search via DuckDuckGo."""
        import asyncio

        logger.info("DuckDuckGo: query=%r num_results=%d", query, num_results)

        try:
            # duckduckgo-search is sync, run in executor
            results = await asyncio.get_event_loop().run_in_executor(
                None, self._sync_search, query, num_results
            )
            logger.info("DuckDuckGo: got %d results for %r", len(results), query)
            return results
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for %r: %s", query, exc)
            return []

    def _sync_search(self, query: str, num_results: int) -> list[SearchResult]:
        """Synchronous search implementation."""
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        results: list[SearchResult] = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=num_results):
                results.append(
                    SearchResult(
                        query=query,
                        title=item.get("title", ""),
                        url=item.get("href", ""),
                        snippet=item.get("body", ""),
                        source_name=_extract_domain(item.get("href", "")),
                    )
                )
        return results


# ---------------------------------------------------------------------------
# Brave Search (requires API key)
# ---------------------------------------------------------------------------


class BraveSearchProvider(SearchProvider):
    """Web search via Brave Search API.

    Requires BRAVE_API_KEY environment variable.
    """

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.environ.get("BRAVE_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "BRAVE_API_KEY not set. Set the environment variable or pass api_key."
            )

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Execute a search via Brave Search API."""
        import httpx

        logger.info("BraveSearch: query=%r num_results=%d", query, num_results)

        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self._api_key,
        }
        params = {
            "q": query,
            "count": min(num_results, 20),
            "freshness": "py",  # past year
        }

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    headers=headers,
                    params=params,
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.warning("Brave search failed for %r: %s", query, exc)
            return []

        results: list[SearchResult] = []
        web_results = data.get("web", {}).get("results", [])

        for item in web_results[:num_results]:
            results.append(
                SearchResult(
                    query=query,
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("description", ""),
                    source_name=item.get("meta_url", {}).get("hostname", "web"),
                )
            )

        logger.info("BraveSearch: got %d results for %r", len(results), query)
        return results


# ---------------------------------------------------------------------------
# LLM-based fallback (uses training data — STALE, last resort only)
# ---------------------------------------------------------------------------


class LLMSearchProvider(SearchProvider):
    """Fallback search using LLM training knowledge.

    WARNING: This uses the model's training data which may be outdated.
    Only used when no real search provider is available.
    """

    def __init__(self, provider) -> None:
        self._provider = provider

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Use LLM to synthesize research findings (stale data warning)."""
        import json

        from mirrorfish.models import AgentTask, WorkItem

        logger.warning(
            "LLMSearch: using stale training data for query=%r (no live search available)",
            query,
        )

        work_item = WorkItem(
            id="llm-search",
            agent_id="research_search",
            round_number=0,
            task_type="key",
            payload={"query": query},
        )

        system_prompt = (
            "You are a research data synthesis agent. Given a query, produce a JSON array "
            "of research findings. Each entry should cite real organizations and data.\n\n"
            "Return ONLY a JSON array (no fences) with objects:\n"
            '{"title": "...", "source": "...", "url": "...", "snippet": "..."}\n\n'
            "Rules:\n"
            "- Use real statistics and reports you know about\n"
            "- Cite real organizations (BLS, Pew Research, Stack Overflow, etc.)\n"
            "- Snippets should contain specific numbers, percentages, findings\n"
            f"- Return exactly {num_results} results\n"
            "- NOTE: Your data may be outdated. Prefer the most recent data you have."
        )

        task = AgentTask(
            work_item=work_item,
            context=f"Research query: {query}",
            system_prompt=system_prompt,
        )

        try:
            response = await self._provider.generate(task)
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
                if content.endswith("```"):
                    content = content[:-3].rstrip()

            data = json.loads(content)
            results: list[SearchResult] = []
            for item in data[:num_results]:
                results.append(
                    SearchResult(
                        query=query,
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("snippet", ""),
                        source_name=item.get("source", "web"),
                    )
                )
            return results
        except Exception as exc:
            logger.warning("LLMSearch synthesis failed for %r: %s", query, exc)
            return []


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_search_provider(llm_provider=None) -> SearchProvider:
    """Factory: returns the best available search provider.

    Priority:
    1. BraveSearchProvider — if BRAVE_API_KEY is set
    2. DuckDuckGoSearchProvider — free, real-time, no key needed
    3. LLMSearchProvider — fallback using LLM knowledge (may be stale)
    """
    # 1. Brave (if key available)
    brave_key = os.environ.get("BRAVE_API_KEY", "")
    if brave_key:
        logger.info("Using BraveSearchProvider (API key found)")
        return BraveSearchProvider(api_key=brave_key)

    # 2. DuckDuckGo (free, real-time)
    try:
        try:
            from ddgs import DDGS  # noqa: F401
        except ImportError:
            from duckduckgo_search import DDGS  # noqa: F401

        logger.info("Using DuckDuckGoSearchProvider (real-time web search)")
        return DuckDuckGoSearchProvider()
    except ImportError:
        logger.warning("ddgs/duckduckgo-search not installed, falling back to LLM search")

    # 3. LLM fallback (stale training data)
    if llm_provider is not None:
        logger.warning("Using LLMSearchProvider (no live search available — data may be stale)")
        return LLMSearchProvider(llm_provider)

    # 4. Final fallback — mock
    from mirrorfish.pipeline.search import MockSearchProvider

    logger.error("No search provider available — using MockSearchProvider")
    return MockSearchProvider()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_domain(url: str) -> str:
    """Extract domain from URL for source_name."""
    try:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        return parsed.hostname or "web"
    except Exception:
        return "web"
