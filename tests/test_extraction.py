"""Tests for mirrorfish.pipeline.extraction — EntityExtractor."""

from __future__ import annotations

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentPersona
from mirrorfish.pipeline.extraction import EntityExtractor, slugify
from mirrorfish.pipeline.seed_schema import (
    Entity,
    Relationship,
    ScenarioParameters,
    SeedDocument,
)


# ─── Helpers ───────────────────────────────────────────────────────────


def _make_seed(
    entities: list[Entity] | None = None,
    relationships: list[Relationship] | None = None,
) -> SeedDocument:
    """Build a minimal SeedDocument for testing."""
    return SeedDocument(
        title="Test Scenario",
        topic="Testing",
        context="A test context.",
        parameters=ScenarioParameters(
            location="Test City",
            domain="governance",
            time_horizon="6 months",
            population_scale="local",
        ),
        entities=entities or [],
        relationships=relationships or [],
        stakes=[],
        key_questions=[],
        raw_prompt="test prompt",
    )


def _entity(name: str, etype: str = "person", desc: str = "A person.") -> Entity:
    return Entity(name=name, type=etype, description=desc, relevance="high")


# ─── slugify ───────────────────────────────────────────────────────────


class TestSlugify:
    def test_basic_name(self) -> None:
        assert slugify("Mayor Jane Smith") == "mayor-jane-smith"

    def test_extra_spaces(self) -> None:
        assert slugify("  City  Council  ") == "city-council"

    def test_special_characters(self) -> None:
        assert slugify("Dr. O'Brien (PhD)") == "dr-o-brien-phd"

    def test_numbers_preserved(self) -> None:
        assert slugify("Agent 47") == "agent-47"

    def test_already_slugified(self) -> None:
        assert slugify("already-good") == "already-good"


# ─── extract_key_agents ───────────────────────────────────────────────


class TestExtractKeyAgents:
    def test_happy_path(self) -> None:
        """Entities are converted to personas with correct field mapping."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(
            entities=[
                _entity("Mayor Jane", etype="politician", desc="City mayor"),
                _entity("Local Farmer", etype="resident", desc="Grows wheat"),
            ]
        )

        personas = extractor.extract_key_agents(seed)

        assert len(personas) == 2
        assert all(isinstance(p, AgentPersona) for p in personas)

        p0 = personas[0]
        assert p0.id == "mayor-jane"
        assert p0.name == "Mayor Jane"
        assert p0.role == "politician"
        assert p0.background == "City mayor"
        assert p0.traits == []
        assert p0.initial_opinion is None

        p1 = personas[1]
        assert p1.id == "local-farmer"
        assert p1.name == "Local Farmer"
        assert p1.role == "resident"
        assert p1.background == "Grows wheat"

    def test_truncation(self) -> None:
        """When more entities than key_agent_count, only top-N returned."""
        config = SimulationConfig(key_agent_count=2)
        extractor = EntityExtractor(config)

        entities = [_entity(f"Agent {i}") for i in range(5)]
        seed = _make_seed(entities=entities)

        personas = extractor.extract_key_agents(seed)

        assert len(personas) == 2
        assert personas[0].id == "agent-0"
        assert personas[1].id == "agent-1"

    def test_empty_entities(self) -> None:
        """Empty entities list produces empty result."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(entities=[])
        personas = extractor.extract_key_agents(seed)

        assert personas == []

    def test_duplicate_names_raises(self) -> None:
        """Duplicate entity names (same slug) raise ValueError."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        # Both "Jane Smith" and "jane smith" slugify to "jane-smith"
        seed = _make_seed(
            entities=[
                _entity("Jane Smith"),
                _entity("jane smith"),
            ]
        )

        with pytest.raises(ValueError, match="Duplicate agent ID"):
            extractor.extract_key_agents(seed)

    def test_ids_are_url_safe(self) -> None:
        """Generated IDs contain only lowercase letters, digits, and hyphens."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(
            entities=[
                _entity("Dr. María García-López"),
                _entity("O'Brien & Sons LLC"),
            ]
        )

        personas = extractor.extract_key_agents(seed)

        import re

        for p in personas:
            assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", p.id), (
                f"ID '{p.id}' is not URL-safe"
            )

    def test_ids_are_unique(self) -> None:
        """All generated IDs are distinct."""
        config = SimulationConfig(key_agent_count=20)
        extractor = EntityExtractor(config)

        entities = [_entity(f"Person {chr(65 + i)}") for i in range(10)]
        seed = _make_seed(entities=entities)

        personas = extractor.extract_key_agents(seed)
        ids = [p.id for p in personas]

        assert len(ids) == len(set(ids))


# ─── extract_relationships ────────────────────────────────────────────


class TestExtractRelationships:
    def test_filters_to_known_agents(self) -> None:
        """Only relationships where both parties are in agent_ids are returned."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(
            relationships=[
                Relationship(
                    source="Mayor Jane",
                    target="Local Farmer",
                    type="governs",
                    description="Mayor oversees farmer",
                ),
                Relationship(
                    source="Mayor Jane",
                    target="Unknown Entity",
                    type="knows",
                    description="Should be filtered",
                ),
            ]
        )

        agent_ids = ["mayor-jane", "local-farmer"]
        rels = extractor.extract_relationships(seed, agent_ids)

        assert len(rels) == 1
        assert rels[0] == ("mayor-jane", "local-farmer")

    def test_empty_relationships(self) -> None:
        """Empty relationships list produces empty result."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(relationships=[])
        rels = extractor.extract_relationships(seed, ["some-agent"])

        assert rels == []

    def test_slugification_matches_agent_ids(self) -> None:
        """Relationship sources/targets are slugified to match agent IDs."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(
            relationships=[
                Relationship(
                    source="Dr. Smith",
                    target="Agent 47",
                    type="employs",
                    description="Works together",
                ),
            ]
        )

        agent_ids = ["dr-smith", "agent-47"]
        rels = extractor.extract_relationships(seed, agent_ids)

        assert rels == [("dr-smith", "agent-47")]

    def test_both_parties_must_be_known(self) -> None:
        """Relationship filtered if either party is unknown."""
        config = SimulationConfig(key_agent_count=10)
        extractor = EntityExtractor(config)

        seed = _make_seed(
            relationships=[
                Relationship(
                    source="Known",
                    target="Unknown",
                    type="x",
                    description="x",
                ),
                Relationship(
                    source="Unknown",
                    target="Known",
                    type="x",
                    description="x",
                ),
            ]
        )

        agent_ids = ["known"]
        rels = extractor.extract_relationships(seed, agent_ids)

        assert rels == []
