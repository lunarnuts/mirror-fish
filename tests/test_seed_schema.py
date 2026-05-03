"""Unit tests for mirrorfish.pipeline.seed_schema."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from mirrorfish.pipeline.seed_schema import (
    Entity,
    Relationship,
    ScenarioParameters,
    SeedDocument,
    Stake,
)


# --- Fixtures ---


def _valid_params() -> dict:
    return {
        "location": "San Francisco Bay Area",
        "domain": "housing policy",
        "time_horizon": "2024-2030",
        "population_scale": "regional",
    }


def _valid_entity() -> dict:
    return {
        "name": "City Council",
        "type": "organization",
        "description": "Elected body governing local policy",
        "relevance": "Primary decision-maker on zoning",
    }


def _valid_relationship() -> dict:
    return {
        "source": "City Council",
        "target": "Residents",
        "type": "governs",
        "description": "Council sets policies affecting residents",
    }


def _valid_stake() -> dict:
    return {
        "description": "Housing affordability crisis",
        "affected_entities": ["Residents", "City Council"],
        "magnitude": "high",
    }


def _valid_seed_doc() -> dict:
    return {
        "title": "Bay Area Housing Debate",
        "topic": "Zoning reform and housing density",
        "context": "The Bay Area faces a housing shortage...",
        "parameters": _valid_params(),
        "entities": [_valid_entity()],
        "relationships": [_valid_relationship()],
        "stakes": [_valid_stake()],
        "key_questions": ["Should the city upzone residential areas?"],
        "raw_prompt": "Simulate a debate about housing policy in SF.",
    }


# --- Valid Construction ---


class TestValidConstruction:
    def test_seed_document_minimal(self):
        """SeedDocument can be created with required fields and empty lists."""
        doc = SeedDocument(
            title="Test",
            topic="topic",
            context="ctx",
            parameters=ScenarioParameters(**_valid_params()),
            raw_prompt="raw",
        )
        assert doc.title == "Test"
        assert doc.entities == []
        assert doc.relationships == []
        assert doc.stakes == []
        assert doc.key_questions == []

    def test_seed_document_full(self):
        """SeedDocument with all fields populated."""
        doc = SeedDocument(**_valid_seed_doc())
        assert doc.title == "Bay Area Housing Debate"
        assert len(doc.entities) == 1
        assert doc.entities[0].name == "City Council"
        assert len(doc.relationships) == 1
        assert len(doc.stakes) == 1
        assert doc.stakes[0].magnitude == "high"
        assert len(doc.key_questions) == 1

    def test_entity_construction(self):
        entity = Entity(**_valid_entity())
        assert entity.name == "City Council"
        assert entity.type == "organization"

    def test_relationship_construction(self):
        rel = Relationship(**_valid_relationship())
        assert rel.source == "City Council"
        assert rel.target == "Residents"

    def test_stake_construction(self):
        stake = Stake(**_valid_stake())
        assert stake.magnitude == "high"
        assert "Residents" in stake.affected_entities

    def test_scenario_parameters_construction(self):
        params = ScenarioParameters(**_valid_params())
        assert params.population_scale == "regional"


# --- JSON Round-Trip ---


class TestJsonRoundTrip:
    def test_seed_document_round_trip(self):
        """Serialize to JSON and back without data loss."""
        original = SeedDocument(**_valid_seed_doc())
        json_str = original.model_dump_json()
        restored = SeedDocument.model_validate_json(json_str)
        assert restored == original

    def test_seed_document_dict_round_trip(self):
        """Serialize to dict and back without data loss."""
        original = SeedDocument(**_valid_seed_doc())
        as_dict = original.model_dump()
        restored = SeedDocument.model_validate(as_dict)
        assert restored == original

    def test_json_is_valid_json(self):
        """model_dump_json produces parseable JSON."""
        doc = SeedDocument(**_valid_seed_doc())
        parsed = json.loads(doc.model_dump_json())
        assert parsed["title"] == "Bay Area Housing Debate"


# --- Validation Rejection ---


class TestValidationRejection:
    def test_invalid_magnitude(self):
        """Stake rejects magnitudes outside the Literal set."""
        data = _valid_stake()
        data["magnitude"] = "extreme"
        with pytest.raises(ValidationError) as exc_info:
            Stake(**data)
        assert "magnitude" in str(exc_info.value)

    def test_invalid_population_scale(self):
        """ScenarioParameters rejects scales outside the Literal set."""
        data = _valid_params()
        data["population_scale"] = "galactic"
        with pytest.raises(ValidationError) as exc_info:
            ScenarioParameters(**data)
        assert "population_scale" in str(exc_info.value)

    def test_missing_required_title(self):
        """SeedDocument requires title."""
        data = _valid_seed_doc()
        del data["title"]
        with pytest.raises(ValidationError) as exc_info:
            SeedDocument(**data)
        assert "title" in str(exc_info.value)

    def test_missing_required_raw_prompt(self):
        """SeedDocument requires raw_prompt."""
        data = _valid_seed_doc()
        del data["raw_prompt"]
        with pytest.raises(ValidationError) as exc_info:
            SeedDocument(**data)
        assert "raw_prompt" in str(exc_info.value)

    def test_missing_required_parameters(self):
        """SeedDocument requires parameters."""
        data = _valid_seed_doc()
        del data["parameters"]
        with pytest.raises(ValidationError) as exc_info:
            SeedDocument(**data)
        assert "parameters" in str(exc_info.value)

    def test_entity_missing_name(self):
        """Entity requires name."""
        data = _valid_entity()
        del data["name"]
        with pytest.raises(ValidationError):
            Entity(**data)

    def test_relationship_missing_source(self):
        """Relationship requires source."""
        data = _valid_relationship()
        del data["source"]
        with pytest.raises(ValidationError):
            Relationship(**data)


# --- to_markdown Output Structure ---


class TestToMarkdown:
    def test_contains_title_heading(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert md.startswith("# Bay Area Housing Debate")

    def test_contains_topic(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "**Topic:** Zoning reform and housing density" in md

    def test_contains_context_section(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Context" in md
        assert "The Bay Area faces a housing shortage..." in md

    def test_contains_parameters_section(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Scenario Parameters" in md
        assert "**Location:** San Francisco Bay Area" in md
        assert "**Population Scale:** regional" in md

    def test_contains_entities_section(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Entities" in md
        assert "### City Council (organization)" in md
        assert "*Relevance:* Primary decision-maker on zoning" in md

    def test_contains_relationships_section(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Relationships" in md
        assert "**City Council** → **Residents** (governs)" in md

    def test_contains_stakes_section(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Stakes" in md
        assert "[HIGH] Housing affordability crisis" in md

    def test_contains_key_questions(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Key Questions" in md
        assert "1. Should the city upzone residential areas?" in md

    def test_contains_raw_prompt(self):
        doc = SeedDocument(**_valid_seed_doc())
        md = doc.to_markdown()
        assert "## Raw Prompt" in md
        assert "> Simulate a debate about housing policy in SF." in md

    def test_empty_lists_omit_sections(self):
        """When lists are empty, corresponding sections are absent."""
        doc = SeedDocument(
            title="Minimal",
            topic="t",
            context="c",
            parameters=ScenarioParameters(**_valid_params()),
            raw_prompt="r",
        )
        md = doc.to_markdown()
        assert "## Entities" not in md
        assert "## Relationships" not in md
        assert "## Stakes" not in md
        assert "## Key Questions" not in md
