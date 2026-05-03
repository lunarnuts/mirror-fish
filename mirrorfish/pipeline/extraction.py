"""Entity extraction — transforms SeedDocument entities into AgentPersona objects."""

from __future__ import annotations

import logging
import re

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentPersona
from mirrorfish.pipeline.seed_schema import SeedDocument

logger = logging.getLogger(__name__)


def slugify(name: str) -> str:
    """Convert a name to a URL-safe, lowercase, hyphen-separated ID.

    Examples:
        "Mayor Jane Smith" → "mayor-jane-smith"
        "City Council"      → "city-council"
    """
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = slug.strip("-")
    return slug


class EntityExtractor:
    """Converts SeedDocument entities into AgentPersona objects for key agents.

    This is a pure data-transformation step — no LLM calls.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self._config = config

    def extract_key_agents(self, seed: SeedDocument) -> list[AgentPersona]:
        """Map seed entities to AgentPersona objects.

        Entities are ranked by list order (proxy for relevance).
        If more entities exist than *key_agent_count*, only the top-N are kept.

        Raises:
            ValueError: If two entities produce the same slugified ID.
        """
        logger.info(
            "Extracting key agents from %d entities (limit=%d)",
            len(seed.entities),
            self._config.key_agent_count,
        )

        entities = seed.entities[: self._config.key_agent_count]

        if len(entities) < len(seed.entities):
            logger.warning(
                "Entity count truncated from %d to %d",
                len(seed.entities),
                len(entities),
            )

        personas: list[AgentPersona] = []
        seen_ids: set[str] = set()

        for entity in entities:
            agent_id = slugify(entity.name)

            if agent_id in seen_ids:
                raise ValueError(
                    f"Duplicate agent ID '{agent_id}' generated from entity name '{entity.name}'"
                )
            seen_ids.add(agent_id)

            persona = AgentPersona(
                id=agent_id,
                name=entity.name,
                role=entity.type,
                background=entity.description,
                traits=[],
                initial_opinion=None,
            )
            personas.append(persona)

        logger.info("Extracted %d key agent personas", len(personas))
        return personas

    def extract_relationships(
        self, seed: SeedDocument, agent_ids: list[str]
    ) -> list[tuple[str, str]]:
        """Extract relationships between known agents.

        Converts SeedDocument.relationships to (source_id, target_id) tuples,
        filtering out any relationship where either party isn't in *agent_ids*.
        """
        logger.info(
            "Extracting relationships from %d seed relationships",
            len(seed.relationships),
        )

        agent_id_set = set(agent_ids)
        result: list[tuple[str, str]] = []

        for rel in seed.relationships:
            source_id = slugify(rel.source)
            target_id = slugify(rel.target)

            if source_id in agent_id_set and target_id in agent_id_set:
                result.append((source_id, target_id))

        logger.info(
            "Extracted %d relationships (filtered from %d)",
            len(result),
            len(seed.relationships),
        )
        return result
