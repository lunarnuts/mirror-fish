"""Integration tests for ResearchAgent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.models import WorkItem
from mirrorfish.pipeline.credibility import ConfidenceLevel
from mirrorfish.pipeline.distributions import DistributionParams
from mirrorfish.pipeline.research_agent import ResearchAgent, ResearchParseError
from mirrorfish.pipeline.search import MockSearchProvider, SearchResult
from mirrorfish.pipeline.seed_schema import SeedDocument
from mirrorfish.providers.base import LLMResponse, ProviderError
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_seed() -> SeedDocument:
    """Create a minimal SeedDocument for testing."""
    return SeedDocument(
        title="Austin Tech Growth",
        topic="Impact of tech industry growth on Austin community",
        context="Austin TX is experiencing rapid tech sector growth.",
        parameters={
            "location": "Austin, TX",
            "domain": "Technology",
            "time_horizon": "5 years",
            "population_scale": "local",
        },
        entities=[
            {
                "name": "Tech Workers",
                "type": "group",
                "description": "Tech industry employees",
                "relevance": "Primary demographic",
            }
        ],
        relationships=[
            {
                "source": "Tech Workers",
                "target": "Tech Workers",
                "type": "self-reference",
                "description": "Internal dynamics",
            }
        ],
        stakes=[
            {
                "description": "Housing affordability",
                "affected_entities": ["Tech Workers"],
                "magnitude": "high",
            }
        ],
        key_questions=["Will housing remain affordable?"],
        raw_prompt="Test prompt about Austin tech growth",
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestResearchAgentHappyPath:
    """Tests for the normal successful flow."""

    @pytest.mark.asyncio
    async def test_produces_valid_distribution_params(self, tmp_path: Path):
        """MockProvider + MockSearchProvider → valid DistributionParams."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        result = await agent.research_location(_make_seed())

        assert isinstance(result, DistributionParams)
        assert result.location == "Austin, TX"
        assert result.domain == "Technology"
        assert len(result.clusters) >= 2

    @pytest.mark.asyncio
    async def test_confidence_tags_applied(self, tmp_path: Path):
        """Confidence tags reflect search result count (3 default fixtures → HIGH)."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = MockSearchProvider()  # 3 default results
        agent = ResearchAgent(provider, search, config)

        result = await agent.research_location(_make_seed())

        # With 3 search results (>=2), all clusters should get HIGH confidence
        for cluster in result.clusters:
            assert cluster.confidence.level == ConfidenceLevel.HIGH
            assert len(cluster.confidence.sources) >= 2

    @pytest.mark.asyncio
    async def test_work_item_correct_agent_id(self, tmp_path: Path):
        """WorkItem constructed with agent_id='research_agent'."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        await agent.research_location(_make_seed())

        # MockProvider records calls
        assert len(provider.calls) >= 1
        task = provider.calls[0]
        assert task.work_item.agent_id == "research_agent"
        assert task.work_item.id == "research-gen"
        assert task.work_item.task_type == "key"
        assert task.work_item.round_number == 0

    @pytest.mark.asyncio
    async def test_writes_distribution_params_md(self, tmp_path: Path):
        """distribution-params.md written to output dir with expected sections."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        await agent.research_location(_make_seed())

        output_file = tmp_path / "distribution-params.md"
        assert output_file.exists()

        content = output_file.read_text()
        assert "# Distribution Parameters" in content
        assert "## Archetype Clusters" in content
        assert "## Raw Sources" in content
        assert "## Overall Confidence" in content
        assert "Tech Professionals" in content

    @pytest.mark.asyncio
    async def test_raw_sources_included(self, tmp_path: Path):
        """Raw search sources are included in output params."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        result = await agent.research_location(_make_seed())

        # Should include the mock search results as raw sources
        assert len(result.raw_sources) > 0
        assert any("Census Explorer" in r.source_name for r in result.raw_sources)

    @pytest.mark.asyncio
    async def test_no_sources_gives_low_confidence(self, tmp_path: Path):
        """With 0 search results, confidence should be LOW."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = MockSearchProvider(results=[])  # No results at all
        agent = ResearchAgent(provider, search, config)

        result = await agent.research_location(_make_seed())

        for cluster in result.clusters:
            assert cluster.confidence.level == ConfidenceLevel.LOW


# ---------------------------------------------------------------------------
# Parse failure + retry
# ---------------------------------------------------------------------------


class TestResearchAgentRetry:
    """Tests for retry behavior on parse failure."""

    @pytest.mark.asyncio
    async def test_retry_succeeds_after_initial_failure(self, tmp_path: Path):
        """First response is invalid, retry returns valid JSON."""
        from mirrorfish.providers.mock import _DEFAULT_RESEARCH_JSON

        call_count = 0

        class RetryProvider(MockProvider):
            async def generate(self, task):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return LLMResponse(
                        content="not valid json at all {{{",
                        model="mock-v1",
                        input_tokens=10,
                        output_tokens=5,
                        latency_ms=0.0,
                        raw_response=None,
                    )
                return LLMResponse(
                    content=_DEFAULT_RESEARCH_JSON,
                    model="mock-v1",
                    input_tokens=10,
                    output_tokens=50,
                    latency_ms=0.0,
                    raw_response=None,
                )

        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = RetryProvider()
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        result = await agent.research_location(_make_seed())

        assert isinstance(result, DistributionParams)
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_raises_parse_error_after_both_failures(self, tmp_path: Path):
        """Both attempts fail → ResearchParseError with raw_content."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider(response_content="totally invalid {{{")
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        with pytest.raises(ResearchParseError) as exc_info:
            await agent.research_location(_make_seed())

        assert exc_info.value.raw_content == "totally invalid {{{"


# ---------------------------------------------------------------------------
# Provider error propagation
# ---------------------------------------------------------------------------


class TestResearchAgentErrors:
    """Tests for error propagation."""

    @pytest.mark.asyncio
    async def test_provider_error_propagates(self, tmp_path: Path):
        """ProviderError from LLM provider bubbles up directly."""
        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider(should_raise=ProviderError("LLM is down"))
        search = MockSearchProvider()
        agent = ResearchAgent(provider, search, config)

        with pytest.raises(ProviderError, match="LLM is down"):
            await agent.research_location(_make_seed())

    @pytest.mark.asyncio
    async def test_search_failure_continues_gracefully(self, tmp_path: Path):
        """Search failures are logged as warnings but don't stop the pipeline."""

        class FailingSearchProvider(MockSearchProvider):
            async def search(self, query: str, num_results: int = 5):
                raise RuntimeError("Search API timeout")

        config = SimulationConfig(provider="mock", output_dir=str(tmp_path))
        provider = MockProvider()
        search = FailingSearchProvider()
        agent = ResearchAgent(provider, search, config)

        # Should still produce results (with LOW confidence since no search results)
        result = await agent.research_location(_make_seed())
        assert isinstance(result, DistributionParams)
        # With no search results, confidence should be LOW
        for cluster in result.clusters:
            assert cluster.confidence.level == ConfidenceLevel.LOW
