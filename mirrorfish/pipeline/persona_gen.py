"""Persona generation — orchestrates key/crowd persona synthesis and file output.

Takes a SeedDocument + DistributionParams, extracts key agent personas via
EntityExtractor, generates crowd persona backgrounds via LLM, builds the
RelationshipGraph, and writes output files.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentPersona, AgentTask, WorkItem
from mirrorfish.pipeline.distributions import ArchetypeCluster, DistributionParams
from mirrorfish.pipeline.extraction import EntityExtractor, slugify
from mirrorfish.pipeline.graph import RelationshipGraph
from mirrorfish.pipeline.seed_schema import SeedDocument
from mirrorfish.prompts import load_prompt
from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PersonaParseError(Exception):
    """Raised when crowd persona LLM response cannot be parsed after retry."""

    def __init__(self, message: str, *, raw_content: str) -> None:
        super().__init__(message)
        self.raw_content = raw_content


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


class PersonaResult(BaseModel):
    """Complete output of the persona generation pipeline."""

    model_config = {"arbitrary_types_allowed": True}

    key_personas: list[AgentPersona]
    crowd_personas: list[AgentPersona]
    persona_registry: dict[str, AgentPersona]

    _graph: RelationshipGraph | None = None

    @property
    def graph(self) -> RelationshipGraph | None:
        return self._graph

    def set_graph(self, graph: RelationshipGraph) -> None:
        self._graph = graph


# ---------------------------------------------------------------------------
# PersonaGenerator
# ---------------------------------------------------------------------------

class PersonaGenerator:
    """Orchestrates persona generation: key agents from seed, crowd from LLM.

    Follows the pipeline agent pattern (MEM041): constructs synthetic WorkItem
    with agent_id='persona_generator', calls provider.generate(), parses JSON
    response. Single retry with error context on parse failure.
    """

    def __init__(self, provider: LLMProvider, config: SimulationConfig) -> None:
        self._provider = provider
        self._config = config

    async def generate(
        self, seed: SeedDocument, distributions: DistributionParams
    ) -> PersonaResult:
        """Generate key + crowd personas and build the relationship graph.

        Args:
            seed: The scenario seed document with entities/relationships.
            distributions: Archetype clusters with frequency weights.

        Returns:
            PersonaResult with all personas, registry, and connected graph.

        Raises:
            PersonaParseError: If crowd persona LLM response fails after retry.
            ProviderError: If the underlying LLM provider fails.
        """
        logger.info(
            "Persona generation started: key_agent_count=%d, crowd_agent_count=%d",
            self._config.key_agent_count,
            self._config.crowd_agent_count,
        )

        # 1. Extract key agent personas from seed entities
        extractor = EntityExtractor(self._config)
        key_personas = extractor.extract_key_agents(seed)

        # 2. Generate crowd personas from archetype clusters
        crowd_personas = await self._generate_crowd_personas(distributions)

        # 2b. Deduplicate names across key + crowd personas
        crowd_personas = await self._deduplicate_names(crowd_personas, key_personas)

        # 3. Build relationship graph
        key_ids = [p.id for p in key_personas]
        crowd_ids = [p.id for p in crowd_personas]
        seed_relationships = extractor.extract_relationships(seed, key_ids)

        graph = RelationshipGraph()
        graph.build_from_agents(key_ids, crowd_ids, seed_relationships)
        graph.validate_connectivity()

        # 4. Build registry
        all_personas = key_personas + crowd_personas
        registry: dict[str, AgentPersona] = {p.id: p for p in all_personas}

        # 5. Assemble result
        result = PersonaResult(
            key_personas=key_personas,
            crowd_personas=crowd_personas,
            persona_registry=registry,
        )
        result.set_graph(graph)

        logger.info(
            "Persona generation complete: %d key agents, %d crowd agents, %d total",
            len(key_personas),
            len(crowd_personas),
            len(registry),
        )
        return result

    async def _generate_crowd_personas(
        self, distributions: DistributionParams
    ) -> list[AgentPersona]:
        """Generate crowd personas by calling LLM for each cluster."""
        crowd_personas: list[AgentPersona] = []

        if not distributions.clusters:
            logger.warning("No archetype clusters — skipping crowd generation")
            return crowd_personas

        # Compute allocation per cluster proportional to frequency
        allocations = self._compute_cluster_allocations(distributions.clusters)

        for cluster, count in zip(distributions.clusters, allocations):
            if count == 0:
                continue

            cluster_slug = slugify(cluster.name)
            personas = await self._generate_cluster_personas(cluster, cluster_slug, count)
            crowd_personas.extend(personas)

        return crowd_personas

    async def _deduplicate_names(
        self,
        crowd: list[AgentPersona],
        key: list[AgentPersona],
    ) -> list[AgentPersona]:
        """Detect and resolve duplicate names across key + crowd personas.

        Key persona names are immutable. Crowd personas with colliding names
        are regenerated with explicit 'use a different name' instruction.
        After 3 failed retries per duplicate, a numeric suffix is appended.
        """
        # Build a case-insensitive set of all taken names (key names immutable)
        taken_lower: set[str] = {p.name.lower() for p in key}
        result: list[AgentPersona] = []

        for persona in crowd:
            name_lower = persona.name.lower()
            if name_lower not in taken_lower:
                taken_lower.add(name_lower)
                result.append(persona)
            else:
                # Name collision — attempt regeneration
                resolved = await self._regenerate_unique_name(
                    persona, taken_lower
                )
                taken_lower.add(resolved.name.lower())
                result.append(resolved)

        return result

    async def _regenerate_unique_name(
        self,
        persona: AgentPersona,
        taken_lower: set[str],
        max_retries: int = 3,
    ) -> AgentPersona:
        """Regenerate a single crowd persona with a unique name.

        Calls the LLM up to max_retries times requesting a different name.
        Falls back to appending a numeric suffix if all retries collide.
        """
        existing_names = sorted(taken_lower)
        names_str = ", ".join(existing_names[:30])  # Cap to avoid huge prompts

        for attempt in range(max_retries):
            context = (
                f"Regenerate this crowd agent persona with a DIFFERENT name. "
                f"Do NOT use any of these names: {names_str}\n\n"
                f"Current persona details:\n"
                f"- Role: {persona.role}\n"
                f"- Background: {persona.background}\n"
                f"- Traits: {', '.join(persona.traits) if persona.traits else 'none'}\n\n"
                f"Return a JSON object with keys: name, background, traits, "
                f"initial_stance, biases, influence_factors.\n"
                f"The name MUST be different from all listed names."
            )

            work_item = WorkItem(
                id=f"dedup-{persona.id}-{attempt}",
                agent_id="persona_generator",
                round_number=0,
                task_type="crowd",
                payload={"cluster": persona.role, "count": 1},
            )

            task = AgentTask(
                work_item=work_item,
                context=context,
                system_prompt=load_prompt("crowd_persona", "system"),
            )

            try:
                response = await self._provider.generate(task)
                new_persona = self._parse_single_persona(
                    response.content, persona.id, persona.role
                )
                if new_persona and new_persona.name.lower() not in taken_lower:
                    logger.debug(
                        "Dedup resolved: '%s' → '%s' on attempt %d",
                        persona.name,
                        new_persona.name,
                        attempt + 1,
                    )
                    return new_persona
            except Exception as exc:
                logger.warning(
                    "Dedup regeneration attempt %d failed for '%s': %s",
                    attempt + 1,
                    persona.id,
                    exc,
                )

        # All retries exhausted — apply numeric suffix fallback
        suffix = 2
        candidate = f"{persona.name}-{suffix}"
        while candidate.lower() in taken_lower:
            suffix += 1
            candidate = f"{persona.name}-{suffix}"

        logger.warning(
            "Dedup fallback: '%s' → '%s' after %d failed retries",
            persona.name,
            candidate,
            max_retries,
        )
        return persona.model_copy(update={"name": candidate})

    def _parse_single_persona(
        self,
        content: str,
        agent_id: str,
        role: str,
    ) -> AgentPersona | None:
        """Parse a single persona JSON object from LLM response."""
        try:
            cleaned = self._strip_fences(content)
            data = json.loads(cleaned)

            # Handle both array-of-one and direct object
            if isinstance(data, list):
                if not data:
                    return None
                data = data[0]

            if not isinstance(data, dict):
                return None

            return AgentPersona(
                id=agent_id,
                name=data.get("name", ""),
                role=role,
                background=data.get("background", ""),
                traits=data.get("traits", []),
                initial_opinion=None,
                initial_stance=data.get("initial_stance"),
                biases=data.get("biases"),
                influence_factors=data.get("influence_factors"),
            )
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.debug("Single persona parse failed: %s", exc)
            return None

    def _compute_cluster_allocations(
        self, clusters: list[ArchetypeCluster]
    ) -> list[int]:
        """Allocate crowd_agent_count across clusters by frequency.

        Uses rounding, then adjusts to ensure total matches crowd_agent_count.
        """
        total = self._config.crowd_agent_count
        raw = [cluster.frequency * total for cluster in clusters]
        allocations = [round(r) for r in raw]

        # Adjust for rounding drift — add/remove from largest cluster
        diff = total - sum(allocations)
        if diff != 0:
            # Find cluster with largest fractional part for adjustment
            largest_idx = max(range(len(clusters)), key=lambda i: raw[i] - allocations[i])
            allocations[largest_idx] += diff

        return allocations

    async def _generate_cluster_personas(
        self,
        cluster: ArchetypeCluster,
        cluster_slug: str,
        count: int,
    ) -> list[AgentPersona]:
        """Call LLM to generate persona backgrounds for one cluster."""
        # Build context prompt describing the cluster
        traits_desc = ""
        for trait in cluster.traits:
            values_str = ", ".join(
                f"{v} ({w:.0%})" for v, w in zip(trait.values, trait.weights)
            )
            traits_desc += f"- {trait.trait_name}: {values_str}\n"

        context = (
            f"Generate {count} realistic crowd agent personas for the "
            f"'{cluster.name}' archetype cluster.\n\n"
            f"Description: {cluster.description}\n\n"
            f"Trait distributions:\n{traits_desc}\n"
            f"Return a JSON array with exactly {count} objects."
        )

        work_item = WorkItem(
            id=f"crowd-gen-{cluster_slug}",
            agent_id="persona_generator",
            round_number=0,
            task_type="crowd",
            payload={"cluster": cluster.name, "count": count},
        )

        task = AgentTask(
            work_item=work_item,
            context=context,
            system_prompt=load_prompt("crowd_persona", "system"),
        )

        response = await self._provider.generate(task)

        # Attempt parse
        personas = self._try_parse_crowd(response.content, cluster_slug, count)
        if personas is not None:
            return personas

        # Retry once with error context (MEM041 pattern)
        logger.warning(
            "First crowd parse failed for cluster '%s', retrying", cluster.name
        )
        parse_error = self._get_parse_error(response.content)

        retry_context = (
            f"{context}\n\n---\n\n"
            f"Your previous response could not be parsed: {parse_error}\n"
            f"Please return ONLY a valid JSON array. No markdown fences.\n\n"
            f"Previous response (truncated):\n{response.content[:300]}"
        )

        retry_task = AgentTask(
            work_item=work_item,
            context=retry_context,
            system_prompt=load_prompt("crowd_persona", "system"),
        )

        retry_response = await self._provider.generate(retry_task)
        personas = self._try_parse_crowd(retry_response.content, cluster_slug, count)

        if personas is not None:
            return personas

        # Both attempts failed
        snippet = retry_response.content[:200]
        logger.error(
            "Crowd persona parse failure after retry for cluster '%s'. Snippet: %s",
            cluster.name,
            snippet,
        )
        raise PersonaParseError(
            f"Failed to parse crowd personas for cluster '{cluster.name}' after retry: {snippet}",
            raw_content=retry_response.content,
        )

    def _try_parse_crowd(
        self, content: str, cluster_slug: str, expected_count: int
    ) -> list[AgentPersona] | None:
        """Attempt to parse LLM response as a JSON array of crowd personas."""
        try:
            cleaned = self._strip_fences(content)
            data = self._parse_json_lenient(cleaned)

            if not isinstance(data, list):
                logger.debug("Expected array, got %s", type(data).__name__)
                return None

            if len(data) == 0:
                logger.debug("Empty array returned")
                return None

            personas: list[AgentPersona] = []
            for i, item in enumerate(data):
                if not isinstance(item, dict):
                    continue
                agent_id = f"{cluster_slug}-{i}"
                persona = AgentPersona(
                    id=agent_id,
                    name=item.get("name", f"Agent {agent_id}"),
                    role=f"crowd-{cluster_slug}",
                    background=item.get("background", ""),
                    traits=item.get("traits", []),
                    initial_opinion=None,
                    initial_stance=item.get("initial_stance"),
                    biases=item.get("biases"),
                    influence_factors=item.get("influence_factors"),
                )
                personas.append(persona)

            if not personas:
                return None

            if len(personas) < expected_count:
                logger.warning(
                    "Parsed %d/%d personas for cluster '%s' (truncated response accepted)",
                    len(personas), expected_count, cluster_slug,
                )

            return personas
        except (json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
            logger.debug("Crowd parse attempt failed: %s", exc)
            return None

    @staticmethod
    def _parse_json_lenient(text: str):
        """Parse JSON, recovering from truncation by trimming incomplete trailing elements."""
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # Try to recover truncated JSON array by finding last complete object
        # Look for the last complete }, then close the array
        last_brace = text.rfind("}")
        if last_brace > 0:
            candidate = text[: last_brace + 1].rstrip().rstrip(",") + "]"
            # Ensure it starts with [
            first_bracket = candidate.find("[")
            if first_bracket >= 0:
                candidate = candidate[first_bracket:]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
        raise json.JSONDecodeError("Cannot recover truncated JSON", text, 0)

    @staticmethod
    def _strip_fences(content: str) -> str:
        """Strip markdown code fences if present."""
        cleaned = content.strip()
        if cleaned.startswith("```"):
            # Remove opening fence line
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            # Remove closing fence
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3].rstrip()
        return cleaned

    @staticmethod
    def _get_parse_error(content: str) -> str:
        """Get a descriptive parse error for retry prompting."""
        try:
            cleaned = content.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].rstrip()
            json.loads(cleaned)
            return "Valid JSON but not in the expected array format."
        except json.JSONDecodeError as exc:
            return f"JSON parse error: {exc}"

    def write_output(self, result: PersonaResult, output_dir: str) -> None:
        """Write all persona output files.

        Creates:
          - {output_dir}/personas/{agent_id}.md for each key agent
          - {output_dir}/crowd-archetypes.md summarizing crowd clusters
          - {output_dir}/relationship-graph.md via graph.to_markdown()
        """
        out = Path(output_dir)
        personas_dir = out / "personas"
        personas_dir.mkdir(parents=True, exist_ok=True)

        # Write key agent persona markdown files
        for persona in result.key_personas:
            persona_path = personas_dir / f"{persona.id}.md"
            persona_path.write_text(
                self._render_persona_md(persona), encoding="utf-8"
            )

        # Write crowd archetypes summary
        archetypes_path = out / "crowd-archetypes.md"
        archetypes_path.write_text(
            self._render_crowd_archetypes_md(result.crowd_personas),
            encoding="utf-8",
        )

        # Write relationship graph
        if result.graph is not None:
            graph_path = out / "relationship-graph.md"
            graph_path.write_text(result.graph.to_markdown(), encoding="utf-8")

        logger.info(
            "Output written: %d persona MDs, crowd-archetypes.md, relationship-graph.md",
            len(result.key_personas),
        )

    @staticmethod
    def _render_persona_md(persona: AgentPersona) -> str:
        """Render a single persona as markdown."""
        lines = [
            f"# {persona.name}",
            "",
            f"**ID:** {persona.id}",
            f"**Role:** {persona.role}",
            "",
            "## Background",
            "",
            persona.background,
            "",
        ]
        if persona.traits:
            lines.append("## Traits")
            lines.append("")
            for trait in persona.traits:
                lines.append(f"- {trait}")
            lines.append("")

        if persona.initial_stance:
            lines.append("## Initial Stance")
            lines.append("")
            lines.append(persona.initial_stance)
            lines.append("")

        if persona.biases:
            lines.append("## Known Biases")
            lines.append("")
            lines.append(persona.biases)
            lines.append("")

        if persona.influence_factors:
            lines.append("## What Would Change Their Mind")
            lines.append("")
            lines.append(persona.influence_factors)
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _render_crowd_archetypes_md(crowd_personas: list[AgentPersona]) -> str:
        """Render crowd archetypes summary markdown."""
        lines = [
            "# Crowd Archetypes",
            "",
        ]

        # Group by role (which encodes cluster)
        clusters: dict[str, list[AgentPersona]] = {}
        for p in crowd_personas:
            clusters.setdefault(p.role, []).append(p)

        for role, members in sorted(clusters.items()):
            cluster_name = role.replace("crowd-", "").replace("-", " ").title()
            lines.append(f"## {cluster_name} ({len(members)} agents)")
            lines.append("")
            for member in members:
                lines.append(f"### {member.name} (`{member.id}`)")
                lines.append("")
                lines.append(member.background)
                lines.append("")
                if member.traits:
                    lines.append(f"**Traits:** {', '.join(member.traits)}")
                    lines.append("")
                if member.initial_stance:
                    lines.append(f"**Stance:** {member.initial_stance}")
                    lines.append("")
                if member.biases:
                    lines.append(f"**Biases:** {member.biases}")
                    lines.append("")

        return "\n".join(lines)
