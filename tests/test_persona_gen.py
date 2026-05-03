"""Tests for PersonaGenerator — crowd synthesis, output, and error handling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentPersona
from mirrorfish.pipeline.distributions import (
    ArchetypeCluster,
    DistributionParams,
    TraitDistribution,
)
from mirrorfish.pipeline.persona_gen import (
    PersonaGenerator,
    PersonaParseError,
    PersonaResult,
)
from mirrorfish.pipeline.credibility import ConfidenceLevel, ConfidenceTag
from mirrorfish.pipeline.seed_schema import (
    Entity,
    Relationship,
    ScenarioParameters,
    SeedDocument,
)
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_seed(num_entities: int = 5) -> SeedDocument:
    """Create a minimal SeedDocument with n entities."""
    entities = [
        Entity(
            name=f"Entity {i}",
            type="person",
            description=f"Description for entity {i}.",
            relevance="Important",
        )
        for i in range(num_entities)
    ]
    relationships = []
    if num_entities >= 2:
        relationships = [
            Relationship(
                source="Entity 0",
                target="Entity 1",
                type="collaborates",
                description="They work together.",
            )
        ]
    return SeedDocument(
        title="Test Scenario",
        topic="Testing persona generation",
        context="A test context.",
        parameters=ScenarioParameters(
            location="Test City",
            domain="Technology",
            time_horizon="1 year",
            population_scale="local",
        ),
        entities=entities,
        relationships=relationships,
        stakes=[],
        key_questions=["Will this work?"],
        raw_prompt="Test prompt",
    )


def _make_distributions(
    clusters: list[tuple[str, float]] | None = None,
) -> DistributionParams:
    """Create DistributionParams with given cluster name/frequency pairs."""
    if clusters is None:
        clusters = [
            ("Tech Workers", 0.4),
            ("Students", 0.35),
            ("Retirees", 0.25),
        ]

    confidence = ConfidenceTag(level=ConfidenceLevel.MEDIUM, reasoning="Test")
    archetype_clusters = [
        ArchetypeCluster(
            name=name,
            description=f"{name} cluster description.",
            frequency=freq,
            traits=[
                TraitDistribution(
                    trait_name="age_group",
                    values=["young", "middle", "senior"],
                    weights=[0.5, 0.3, 0.2],
                    confidence=confidence,
                )
            ],
            confidence=confidence,
        )
        for name, freq in clusters
    ]

    return DistributionParams(
        location="Test City",
        domain="Technology",
        population_description="Test population",
        clusters=archetype_clusters,
        overall_confidence=confidence,
    )


def _config(key_count: int = 5, crowd_count: int = 20) -> SimulationConfig:
    return SimulationConfig(
        key_agent_count=key_count,
        crowd_agent_count=crowd_count,
    )


# ---------------------------------------------------------------------------
# Happy path tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_happy_path():
    """Full pipeline: seed + distributions → PersonaResult with correct counts."""
    config = _config(key_count=5, crowd_count=20)
    provider = MockProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=5)
    distributions = _make_distributions()

    result = await gen.generate(seed, distributions)

    assert isinstance(result, PersonaResult)
    assert len(result.key_personas) == 5
    assert len(result.crowd_personas) == 20
    assert result.graph is not None


@pytest.mark.asyncio
async def test_crowd_allocation_proportional():
    """Crowd allocation is proportional to cluster frequency (±5% tolerance)."""
    config = _config(key_count=3, crowd_count=100)
    provider = MockProvider()
    gen = PersonaGenerator(provider, config)

    clusters = [("Alpha", 0.5), ("Beta", 0.3), ("Gamma", 0.2)]
    seed = _make_seed(num_entities=3)
    distributions = _make_distributions(clusters)

    result = await gen.generate(seed, distributions)

    # Count personas per cluster
    cluster_counts: dict[str, int] = {}
    for p in result.crowd_personas:
        cluster_counts.setdefault(p.role, [])
        cluster_counts[p.role] = cluster_counts.get(p.role, 0) + 1 if isinstance(
            cluster_counts.get(p.role), int
        ) else 1

    # Simpler: count by role prefix
    alpha_count = sum(1 for p in result.crowd_personas if "alpha" in p.role)
    beta_count = sum(1 for p in result.crowd_personas if "beta" in p.role)
    gamma_count = sum(1 for p in result.crowd_personas if "gamma" in p.role)

    # ±5% of total (100 agents → ±5)
    assert abs(alpha_count - 50) <= 5
    assert abs(beta_count - 30) <= 5
    assert abs(gamma_count - 20) <= 5
    assert alpha_count + beta_count + gamma_count == 100


@pytest.mark.asyncio
async def test_all_agent_ids_unique():
    """All agent IDs are unique across key + crowd."""
    config = _config(key_count=5, crowd_count=30)
    provider = MockProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=5)
    distributions = _make_distributions()

    result = await gen.generate(seed, distributions)

    all_ids = [p.id for p in result.key_personas] + [p.id for p in result.crowd_personas]
    assert len(all_ids) == len(set(all_ids))


@pytest.mark.asyncio
async def test_persona_registry_matches_ids():
    """persona_registry dict keys match agent IDs."""
    config = _config(key_count=3, crowd_count=10)
    provider = MockProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=3)
    distributions = _make_distributions()

    result = await gen.generate(seed, distributions)

    # Registry should contain all personas
    all_personas = result.key_personas + result.crowd_personas
    assert len(result.persona_registry) == len(all_personas)
    for persona in all_personas:
        assert persona.id in result.persona_registry
        assert result.persona_registry[persona.id] == persona


# ---------------------------------------------------------------------------
# Output tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_output_creates_files(tmp_path: Path):
    """write_output writes key persona MDs, crowd-archetypes.md, relationship-graph.md."""
    config = _config(key_count=3, crowd_count=10)
    provider = MockProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=3)
    distributions = _make_distributions()

    result = await gen.generate(seed, distributions)
    gen.write_output(result, str(tmp_path))

    # Key persona files
    personas_dir = tmp_path / "personas"
    assert personas_dir.is_dir()
    for persona in result.key_personas:
        persona_file = personas_dir / f"{persona.id}.md"
        assert persona_file.exists()
        content = persona_file.read_text()
        assert persona.name in content

    # Crowd archetypes
    archetypes_file = tmp_path / "crowd-archetypes.md"
    assert archetypes_file.exists()
    archetypes_content = archetypes_file.read_text()
    assert "Crowd Archetypes" in archetypes_content

    # Relationship graph
    graph_file = tmp_path / "relationship-graph.md"
    assert graph_file.exists()
    graph_content = graph_file.read_text()
    assert "Relationship Graph" in graph_content


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parse_failure_triggers_retry():
    """Parse failure on first attempt triggers a single retry."""
    call_count = 0
    valid_json = json.dumps([
        {"name": "Agent 1", "background": "Background 1", "traits": ["t1"]}
    ])

    class RetryMockProvider(MockProvider):
        async def generate(self, task):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call for key agents (seed_agent-like extraction is handled
                # by EntityExtractor directly — no LLM call).
                # Actually, PersonaGenerator calls LLM for crowd only.
                # First crowd call fails, second succeeds.
                from mirrorfish.providers.base import LLMResponse
                return LLMResponse(
                    content="not valid json {{{{",
                    model="mock",
                    input_tokens=10,
                    output_tokens=5,
                    latency_ms=1.0,
                    raw_response=None,
                )
            else:
                from mirrorfish.providers.base import LLMResponse
                return LLMResponse(
                    content=valid_json,
                    model="mock",
                    input_tokens=10,
                    output_tokens=5,
                    latency_ms=1.0,
                    raw_response=None,
                )

    config = _config(key_count=2, crowd_count=1)
    provider = RetryMockProvider()
    gen = PersonaGenerator(provider, config)

    # Only one cluster so only one LLM call pair needed
    seed = _make_seed(num_entities=2)
    distributions = _make_distributions([("Single", 1.0)])

    result = await gen.generate(seed, distributions)

    # Should have made 2 calls (first failed + retry)
    assert call_count == 2
    assert len(result.crowd_personas) == 1


@pytest.mark.asyncio
async def test_permanent_parse_failure_raises_persona_parse_error():
    """PersonaParseError raised on permanent failure (both attempts fail)."""
    from mirrorfish.providers.base import LLMResponse

    class FailingProvider(MockProvider):
        async def generate(self, task):
            return LLMResponse(
                content="this is not json at all!!!",
                model="mock",
                input_tokens=10,
                output_tokens=5,
                latency_ms=1.0,
                raw_response=None,
            )

    config = _config(key_count=2, crowd_count=5)
    provider = FailingProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=2)
    distributions = _make_distributions([("Only", 1.0)])

    with pytest.raises(PersonaParseError) as exc_info:
        await gen.generate(seed, distributions)

    assert exc_info.value.raw_content == "this is not json at all!!!"


@pytest.mark.asyncio
async def test_markdown_fence_stripping():
    """Markdown fences around JSON are stripped before parsing."""
    fenced_json = '```json\n[{"name": "Fenced Agent", "background": "test", "traits": []}]\n```'

    from mirrorfish.providers.base import LLMResponse

    class FencedProvider(MockProvider):
        async def generate(self, task):
            return LLMResponse(
                content=fenced_json,
                model="mock",
                input_tokens=10,
                output_tokens=5,
                latency_ms=1.0,
                raw_response=None,
            )

    config = _config(key_count=2, crowd_count=1)
    provider = FencedProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=2)
    distributions = _make_distributions([("Fenced", 1.0)])

    result = await gen.generate(seed, distributions)
    assert len(result.crowd_personas) == 1
    assert result.crowd_personas[0].name == "Fenced Agent"


# ---------------------------------------------------------------------------
# MockProvider routing test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mock_provider_persona_generator_routing():
    """MockProvider routes agent_id='persona_generator' to valid crowd JSON."""
    from mirrorfish.models import AgentTask, WorkItem

    provider = MockProvider()
    task = AgentTask(
        work_item=WorkItem(
            id="test",
            agent_id="persona_generator",
            round_number=0,
            task_type="crowd",
            payload={"cluster": "TestCluster", "count": 3},
        ),
        context="test context",
        system_prompt="test prompt",
    )

    response = await provider.generate(task)
    data = json.loads(response.content)

    assert isinstance(data, list)
    assert len(data) == 3
    for item in data:
        assert "name" in item
        assert "background" in item
        assert "traits" in item


# ---------------------------------------------------------------------------
# Graph connectivity test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_graph_is_connected_within_3_hops():
    """The resulting graph validates 3-hop connectivity."""
    config = _config(key_count=5, crowd_count=30)
    provider = MockProvider()
    gen = PersonaGenerator(provider, config)

    seed = _make_seed(num_entities=5)
    distributions = _make_distributions()

    result = await gen.generate(seed, distributions)

    # validate_connectivity is called inside generate(); also verify directly
    assert result.graph is not None
    assert result.graph.validate_connectivity(max_hops=3)
