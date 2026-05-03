"""Integration tests for SeedAgent — LLM interaction, parsing, retry, and file I/O."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.pipeline.seed_agent import SeedAgent, SeedParseError
from mirrorfish.pipeline.seed_schema import SeedDocument
from mirrorfish.providers.base import ProviderError
from mirrorfish.providers.mock import MockProvider

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_SEED_JSON = json.dumps(
    {
        "title": "Urban Transit Expansion",
        "topic": "Should the city expand its light rail network?",
        "context": "The city is considering a $2B investment in expanding its light rail system to underserved neighborhoods.",
        "parameters": {
            "location": "Portland, Oregon",
            "domain": "Transportation Policy",
            "time_horizon": "10 years",
            "population_scale": "regional",
        },
        "entities": [
            {
                "name": "City Transit Authority",
                "type": "organization",
                "description": "The municipal body overseeing public transit operations.",
                "relevance": "Primary decision-maker for route planning and budget allocation.",
            },
            {
                "name": "Eastside Residents",
                "type": "community",
                "description": "Residents of underserved eastern neighborhoods.",
                "relevance": "Primary beneficiaries of expansion; currently lack transit access.",
            },
        ],
        "relationships": [
            {
                "source": "City Transit Authority",
                "target": "Eastside Residents",
                "type": "serves",
                "description": "CTA would provide new transit service to eastern communities.",
            }
        ],
        "stakes": [
            {
                "description": "Equitable access to employment centers",
                "affected_entities": ["Eastside Residents"],
                "magnitude": "high",
            }
        ],
        "key_questions": [
            "Will the expansion reduce commute times for underserved communities?",
            "Can the project be completed within budget?",
            "What environmental impact will construction have?",
        ],
    }
)


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Provide a temporary output directory for seed.md writes."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def config(tmp_output_dir: Path) -> SimulationConfig:
    """SimulationConfig pointing to a tmp output dir."""
    return SimulationConfig(output_dir=str(tmp_output_dir))


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


class TestSeedAgentHappyPath:
    """Tests for successful seed generation."""

    @pytest.mark.asyncio
    async def test_generate_from_prompt_creates_seed_document(
        self, config: SimulationConfig, tmp_output_dir: Path
    ) -> None:
        """Provider returns valid JSON → SeedDocument is created and returned."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        result = await agent.generate_from_prompt("Expand light rail in Portland")

        assert isinstance(result, SeedDocument)
        assert result.title == "Urban Transit Expansion"
        assert result.topic == "Should the city expand its light rail network?"
        assert result.parameters.location == "Portland, Oregon"
        assert result.parameters.population_scale == "regional"
        assert len(result.entities) == 2
        assert len(result.relationships) == 1
        assert len(result.stakes) == 1
        assert len(result.key_questions) == 3
        assert result.raw_prompt == "Expand light rail in Portland"

    @pytest.mark.asyncio
    async def test_generate_from_prompt_writes_seed_md(
        self, config: SimulationConfig, tmp_output_dir: Path
    ) -> None:
        """Provider returns valid JSON → seed.md is written to output_dir."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        result = await agent.generate_from_prompt("Expand light rail in Portland")

        seed_path = tmp_output_dir / "seed.md"
        assert seed_path.exists()
        content = seed_path.read_text()
        assert "# Urban Transit Expansion" in content
        assert "**Topic:** Should the city expand its light rail network?" in content
        assert "City Transit Authority" in content
        assert "Eastside Residents" in content

    @pytest.mark.asyncio
    async def test_seed_md_matches_to_markdown_output(
        self, config: SimulationConfig, tmp_output_dir: Path
    ) -> None:
        """seed.md file content should exactly match SeedDocument.to_markdown()."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        result = await agent.generate_from_prompt("Expand light rail in Portland")

        seed_path = tmp_output_dir / "seed.md"
        assert seed_path.read_text() == result.to_markdown()

    @pytest.mark.asyncio
    async def test_generate_from_file(
        self, config: SimulationConfig, tmp_output_dir: Path, tmp_path: Path
    ) -> None:
        """generate_from_file reads a file and delegates to generate_from_prompt."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Expand light rail in Portland")

        result = await agent.generate_from_file(prompt_file)

        assert isinstance(result, SeedDocument)
        assert result.title == "Urban Transit Expansion"
        assert result.raw_prompt == "Expand light rail in Portland"
        # Verify provider was called with file content
        assert len(provider.calls) == 1
        assert provider.calls[0].context == "Expand light rail in Portland"

    @pytest.mark.asyncio
    async def test_strips_markdown_fences(
        self, config: SimulationConfig, tmp_output_dir: Path
    ) -> None:
        """Parser handles JSON wrapped in markdown code fences."""
        fenced = f"```json\n{VALID_SEED_JSON}\n```"
        provider = MockProvider(response_content=fenced)
        agent = SeedAgent(provider=provider, config=config)

        result = await agent.generate_from_prompt("Test prompt")

        assert isinstance(result, SeedDocument)
        assert result.title == "Urban Transit Expansion"


# ---------------------------------------------------------------------------
# Retry and error tests
# ---------------------------------------------------------------------------


class TestSeedAgentRetry:
    """Tests for retry behavior on parse failure."""

    @pytest.mark.asyncio
    async def test_retry_on_invalid_json_then_success(
        self, config: SimulationConfig, tmp_output_dir: Path
    ) -> None:
        """First response is garbage, retry returns valid JSON → succeeds."""
        call_count = 0
        original_generate = MockProvider.generate

        class RetryProvider(MockProvider):
            """Provider that returns invalid JSON on first call, valid on second."""

            async def generate(self, task):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    from mirrorfish.providers.base import LLMResponse

                    return LLMResponse(
                        content="This is not JSON at all, sorry!",
                        model="mock-v1",
                        input_tokens=10,
                        output_tokens=10,
                        latency_ms=0.0,
                    )
                else:
                    from mirrorfish.providers.base import LLMResponse

                    return LLMResponse(
                        content=VALID_SEED_JSON,
                        model="mock-v1",
                        input_tokens=10,
                        output_tokens=50,
                        latency_ms=0.0,
                    )

        provider = RetryProvider()
        agent = SeedAgent(provider=provider, config=config)

        result = await agent.generate_from_prompt("Test prompt for retry")

        assert call_count == 2
        assert isinstance(result, SeedDocument)
        assert result.title == "Urban Transit Expansion"
        assert (tmp_output_dir / "seed.md").exists()

    @pytest.mark.asyncio
    async def test_both_attempts_fail_raises_seed_parse_error(
        self, config: SimulationConfig
    ) -> None:
        """Both parse attempts fail → SeedParseError raised with raw_content."""
        provider = MockProvider(response_content="not json either time")
        agent = SeedAgent(provider=provider, config=config)

        with pytest.raises(SeedParseError) as exc_info:
            await agent.generate_from_prompt("Test prompt")

        assert "not json either time" in exc_info.value.raw_content

    @pytest.mark.asyncio
    async def test_provider_error_propagates(self, config: SimulationConfig) -> None:
        """ProviderError from the underlying provider propagates unchanged."""
        error = ProviderError("API key invalid")
        provider = MockProvider(should_raise=error)
        agent = SeedAgent(provider=provider, config=config)

        with pytest.raises(ProviderError, match="API key invalid"):
            await agent.generate_from_prompt("Test prompt")


# ---------------------------------------------------------------------------
# WorkItem / AgentTask construction tests
# ---------------------------------------------------------------------------


class TestSeedAgentTaskConstruction:
    """Tests for proper WorkItem and AgentTask construction."""

    @pytest.mark.asyncio
    async def test_constructs_synthetic_work_item(
        self, config: SimulationConfig
    ) -> None:
        """SeedAgent creates a WorkItem with expected fields."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        await agent.generate_from_prompt("My prompt")

        assert len(provider.calls) == 1
        task = provider.calls[0]
        assert task.work_item.id == "seed-gen"
        assert task.work_item.agent_id == "seed_agent"
        assert task.work_item.round_number == 0
        assert task.work_item.task_type == "key"
        assert task.work_item.payload == {"prompt": "My prompt"}

    @pytest.mark.asyncio
    async def test_context_contains_user_prompt(
        self, config: SimulationConfig
    ) -> None:
        """AgentTask.context should contain the user prompt."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        await agent.generate_from_prompt("My complex prompt about healthcare")

        task = provider.calls[0]
        assert task.context == "My complex prompt about healthcare"

    @pytest.mark.asyncio
    async def test_system_prompt_contains_schema_instructions(
        self, config: SimulationConfig
    ) -> None:
        """AgentTask.system_prompt includes JSON schema and extraction rules."""
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        await agent.generate_from_prompt("Test")

        task = provider.calls[0]
        assert "JSON" in task.system_prompt
        assert "entities" in task.system_prompt
        assert "relationships" in task.system_prompt
        assert "population_scale" in task.system_prompt


# ---------------------------------------------------------------------------
# Output directory handling
# ---------------------------------------------------------------------------


class TestSeedAgentOutputDir:
    """Tests for output directory creation."""

    @pytest.mark.asyncio
    async def test_creates_output_dir_if_missing(self, tmp_path: Path) -> None:
        """output_dir is created if it doesn't exist."""
        nested_dir = tmp_path / "deep" / "nested" / "output"
        config = SimulationConfig(output_dir=str(nested_dir))
        provider = MockProvider(response_content=VALID_SEED_JSON)
        agent = SeedAgent(provider=provider, config=config)

        await agent.generate_from_prompt("Test prompt")

        assert (nested_dir / "seed.md").exists()
