"""ResearchAgent — researches location demographics and synthesizes distribution parameters."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from mirrorfish.models import AgentTask, WorkItem
from mirrorfish.pipeline.credibility import ConfidenceTag, CredibilityProtocol
from mirrorfish.pipeline.distributions import ArchetypeCluster, DistributionParams, TraitDistribution
from mirrorfish.pipeline.search import SearchProvider, SearchResult
from mirrorfish.providers.base import ProviderError

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt for distribution synthesis
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a demographic research synthesis agent. Given search results about a \
location's demographics and a domain of interest, produce structured distribution \
parameters as a JSON object conforming exactly to this schema:

{
  "location": "<geographic location>",
  "domain": "<policy domain or subject area>",
  "population_description": "<brief description of the population>",
  "clusters": [
    {
      "name": "<archetype name>",
      "description": "<1-2 sentence description>",
      "frequency": <float 0.0-1.0>,
      "traits": [
        {
          "trait_name": "<trait name>",
          "values": ["value1", "value2"],
          "weights": [0.6, 0.4]
        }
      ]
    }
  ],
  "methodology_notes": "<brief notes on methodology and limitations>"
}

Rules:
- Return ONLY the JSON object, no markdown fences, no explanation.
- Cluster frequencies should sum to approximately 1.0.
- Trait weights within each trait should sum to 1.0.
- Base your distributions on the search results provided.
- Include 2-4 archetype clusters covering the major population segments.
- Traits should include demographics (age, income, education) and opinion-relevant factors.
"""

_RETRY_PROMPT = """\
Your previous response was not valid JSON. The parse error was:

{error}

Please return ONLY a valid JSON object conforming to the schema. No markdown fences, \
no explanation text — just the raw JSON object.
"""


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ResearchParseError(Exception):
    """Raised when the LLM response cannot be parsed into DistributionParams."""

    def __init__(self, message: str, *, raw_content: str) -> None:
        super().__init__(message)
        self.raw_content = raw_content


# ---------------------------------------------------------------------------
# ResearchAgent
# ---------------------------------------------------------------------------


class ResearchAgent:
    """Researches real demographic data and synthesizes archetype distributions.

    Uses SearchProvider to gather data, then LLMProvider to synthesize
    structured DistributionParams with confidence tags from CredibilityProtocol.
    """

    def __init__(
        self, provider: LLMProvider, search: SearchProvider, config: SimulationConfig
    ) -> None:
        self._provider = provider
        self._search = search
        self._config = config
        self._credibility = CredibilityProtocol()

    async def research_location(self, seed: "SeedDocument") -> DistributionParams:
        """Research demographics for the seed location and synthesize distributions.

        Args:
            seed: A SeedDocument with parameters.location, parameters.domain, etc.

        Returns:
            DistributionParams with confidence-tagged archetype clusters.

        Raises:
            ResearchParseError: If the LLM response cannot be parsed after retry.
            ProviderError: If the underlying provider fails.
        """
        from mirrorfish.pipeline.seed_schema import SeedDocument  # noqa: F811

        logger.info(
            "Research started for location=%r domain=%r",
            seed.parameters.location,
            seed.parameters.domain,
        )

        # Build search queries from seed parameters
        queries = self._build_queries(seed)

        # Execute searches
        all_results: list[SearchResult] = []
        for query in queries:
            try:
                results = await self._search.search(query, num_results=5)
                all_results.extend(results)
            except Exception as exc:
                logger.warning("Search failed for query=%r: %s", query, exc)

        # Construct synthesis prompt with search context
        search_context = self._format_search_context(all_results)
        user_prompt = (
            f"Location: {seed.parameters.location}\n"
            f"Domain: {seed.parameters.domain}\n"
            f"Population scale: {seed.parameters.population_scale}\n\n"
            f"Search results:\n{search_context}"
        )

        # Create synthetic WorkItem for provider.generate()
        work_item = WorkItem(
            id="research-gen",
            agent_id="research_agent",
            round_number=0,
            task_type="key",
            payload={"location": seed.parameters.location, "domain": seed.parameters.domain},
        )

        task = AgentTask(
            work_item=work_item,
            context=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
        )

        response = await self._provider.generate(task)

        # Attempt to parse the initial response
        params = self._try_parse(response.content, all_results)
        if params is not None:
            self._write_output(params)
            logger.info("Research complete — %d clusters produced", len(params.clusters))
            return params

        # Retry once with error context
        logger.warning("First research parse attempt failed, retrying with error guidance")
        parse_error = self._get_parse_error(response.content)

        retry_context = (
            f"{user_prompt}\n\n---\n\n"
            f"{_RETRY_PROMPT.format(error=parse_error)}\n\n"
            f"Original response that failed:\n{response.content[:500]}"
        )

        retry_task = AgentTask(
            work_item=work_item,
            context=retry_context,
            system_prompt=_SYSTEM_PROMPT,
        )

        retry_response = await self._provider.generate(retry_task)
        params = self._try_parse(retry_response.content, all_results)

        if params is not None:
            self._write_output(params)
            logger.info("Research complete (after retry) — %d clusters produced", len(params.clusters))
            return params

        # Both attempts failed
        snippet = retry_response.content[:200]
        logger.error("Research parse failure after retry. Response snippet: %s", snippet)
        raise ResearchParseError(
            f"Failed to parse LLM response as DistributionParams after retry: {snippet}",
            raw_content=retry_response.content,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_queries(self, seed: "SeedDocument") -> list[str]:
        """Build search queries from seed parameters — topic-specific research."""
        from mirrorfish.pipeline.seed_schema import SeedDocument  # noqa: F811

        domain = seed.parameters.domain
        topic = seed.topic

        queries = [
            f"{domain} statistics data 2025 2026",
            f"{topic} survey research 2025 2026",
            f"{domain} workforce impact trends 2026",
            f"{domain} industry forecast predictions 2026",
        ]

        # Add entity-specific queries
        for entity in seed.entities[:3]:
            queries.append(f"{entity.name} {domain} 2025 2026 impact")

        # Add stake-specific queries
        for stake in seed.stakes[:2]:
            queries.append(f"{stake.description} data 2025 2026")

        return queries[:8]  # Cap at 8 queries

    def _format_search_context(self, results: list[SearchResult]) -> str:
        """Format search results into a context string for the LLM."""
        if not results:
            return "(No search results available)"

        lines: list[str] = []
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r.title} ({r.source_name})")
            lines.append(f"    URL: {r.url}")
            lines.append(f"    {r.snippet}")
            lines.append("")
        return "\n".join(lines)

    def _try_parse(
        self, content: str, search_results: list[SearchResult]
    ) -> DistributionParams | None:
        """Attempt to parse LLM content as JSON into DistributionParams."""
        try:
            # Strip markdown code fences if present
            cleaned = content.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].rstrip()

            data = json.loads(cleaned)

            # Apply confidence tags to each cluster using CredibilityProtocol
            clusters: list[ArchetypeCluster] = []
            for cluster_data in data.get("clusters", []):
                # Build traits with confidence tags
                traits: list[TraitDistribution] = []
                for trait_data in cluster_data.get("traits", []):
                    tag = self._credibility.tag_confidence(
                        f"{cluster_data.get('name', '')} - {trait_data.get('trait_name', '')}",
                        search_results,
                    )
                    traits.append(
                        TraitDistribution(
                            trait_name=trait_data["trait_name"],
                            values=trait_data["values"],
                            weights=trait_data["weights"],
                            confidence=tag,
                        )
                    )

                # Cluster-level confidence
                cluster_tag = self._credibility.tag_confidence(
                    cluster_data.get("name", ""),
                    search_results,
                )

                clusters.append(
                    ArchetypeCluster(
                        name=cluster_data["name"],
                        description=cluster_data["description"],
                        frequency=cluster_data["frequency"],
                        traits=traits,
                        confidence=cluster_tag,
                    )
                )

            # Overall confidence
            all_tags = [c.confidence for c in clusters]
            for c in clusters:
                all_tags.extend(t.confidence for t in c.traits)
            overall_level = self._credibility.assess_overall(all_tags)
            overall_tag = ConfidenceTag(
                level=overall_level,
                sources=search_results,
                reasoning=f"Overall assessment based on {len(search_results)} search results "
                f"across {len(clusters)} archetype clusters.",
            )

            return DistributionParams(
                location=data.get("location", ""),
                domain=data.get("domain", ""),
                population_description=data.get("population_description", ""),
                clusters=clusters,
                overall_confidence=overall_tag,
                raw_sources=search_results,
                methodology_notes=data.get("methodology_notes", ""),
            )

        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            logger.debug("Research parse attempt failed: %s", exc)
            return None

    def _get_parse_error(self, content: str) -> str:
        """Get a descriptive parse error for retry prompting."""
        try:
            cleaned = content.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].rstrip()
            json.loads(cleaned)
            return "Valid JSON but does not match the required distribution schema."
        except json.JSONDecodeError as exc:
            return f"JSON parse error: {exc}"

    def _write_output(self, params: DistributionParams) -> None:
        """Write distribution-params.md to config.output_dir."""
        output_dir = Path(self._config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "distribution-params.md"
        output_path.write_text(params.to_markdown(), encoding="utf-8")
        logger.debug("Wrote distribution-params.md to %s", output_path)
