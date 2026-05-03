"""Distribution parameter schemas for the research agent pipeline.

Defines Pydantic models for archetype clusters and trait distributions
that are the output of the research agent's synthesis step.

Note: ConfidenceLevel and ConfidenceTag are defined locally here for now.
T02 will create the canonical version in credibility.py, and T03 will
consolidate imports.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator

from mirrorfish.pipeline.search import SearchResult


# ---------------------------------------------------------------------------
# Confidence types (local definition — canonical source will be credibility.py)
# ---------------------------------------------------------------------------


class ConfidenceLevel(str, Enum):
    """Confidence level for a research finding.

    HIGH: Dual-source corroboration with quantitative data.
    MEDIUM: Single reliable source or structural analogue.
    LOW: Inferred from indirect evidence or expert judgment.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ConfidenceTag(BaseModel):
    """A confidence annotation tracing a claim back to its sources.

    Every distribution parameter carries a ConfidenceTag so that
    downstream consumers can assess reliability and trace provenance.
    """

    level: ConfidenceLevel
    sources: list[SearchResult] = Field(default_factory=list)
    reasoning: str


# ---------------------------------------------------------------------------
# Distribution schemas
# ---------------------------------------------------------------------------


class TraitDistribution(BaseModel):
    """Probability distribution for a single demographic/behavioral trait.

    The weights list must sum to approximately 1.0 (within tolerance)
    and have the same length as values.
    """

    trait_name: str
    values: list[str] = Field(min_length=1)
    weights: list[float] = Field(min_length=1)
    confidence: ConfidenceTag

    @field_validator("weights")
    @classmethod
    def weights_sum_to_one(cls, v: list[float]) -> list[float]:
        """Validate that weights sum approximately to 1.0."""
        total = sum(v)
        if not (0.95 <= total <= 1.05):
            msg = f"Weights must sum to ~1.0, got {total:.4f}"
            raise ValueError(msg)
        # All weights must be non-negative
        if any(w < 0 for w in v):
            msg = "All weights must be non-negative"
            raise ValueError(msg)
        return v

    @field_validator("values")
    @classmethod
    def values_not_empty_strings(cls, v: list[str]) -> list[str]:
        """Validate that no value is an empty string."""
        if any(not val.strip() for val in v):
            msg = "Values must not be empty strings"
            raise ValueError(msg)
        return v


class ArchetypeCluster(BaseModel):
    """A cluster of agents sharing similar trait distributions.

    frequency represents the proportion of the population that
    belongs to this archetype (0.0 to 1.0).
    """

    name: str
    description: str
    frequency: float = Field(ge=0.0, le=1.0)
    traits: list[TraitDistribution] = Field(default_factory=list)
    confidence: ConfidenceTag


class DistributionParams(BaseModel):
    """Complete distribution parameters produced by the research agent.

    This is the primary output artifact — it gets rendered to
    distribution-params.md for human review and consumed by the
    persona generator.
    """

    location: str
    domain: str
    population_description: str
    clusters: list[ArchetypeCluster] = Field(default_factory=list)
    overall_confidence: ConfidenceTag
    raw_sources: list[SearchResult] = Field(default_factory=list)
    methodology_notes: str = ""

    def to_markdown(self) -> str:
        """Render distribution parameters as a Markdown document.

        Produces distribution-params.md format with full source audit trail.
        """
        lines: list[str] = []

        # Header
        lines.append("# Distribution Parameters")
        lines.append("")
        lines.append(f"**Location:** {self.location}")
        lines.append(f"**Domain:** {self.domain}")
        lines.append(f"**Population:** {self.population_description}")
        lines.append("")

        # Overall confidence
        lines.append("## Overall Confidence")
        lines.append("")
        lines.append(f"**Level:** {self.overall_confidence.level.value.upper()}")
        lines.append(f"**Reasoning:** {self.overall_confidence.reasoning}")
        lines.append("")

        # Methodology
        if self.methodology_notes:
            lines.append("## Methodology")
            lines.append("")
            lines.append(self.methodology_notes)
            lines.append("")

        # Archetype clusters
        if self.clusters:
            lines.append("## Archetype Clusters")
            lines.append("")
            for cluster in self.clusters:
                lines.append(
                    f"### {cluster.name} "
                    f"({cluster.frequency:.0%} of population)"
                )
                lines.append("")
                lines.append(cluster.description)
                lines.append("")
                lines.append(
                    f"*Confidence: {cluster.confidence.level.value.upper()} "
                    f"— {cluster.confidence.reasoning}*"
                )
                lines.append("")

                if cluster.traits:
                    lines.append("| Trait | Values | Weights | Confidence |")
                    lines.append("|-------|--------|---------|------------|")
                    for trait in cluster.traits:
                        values_str = ", ".join(trait.values)
                        weights_str = ", ".join(f"{w:.2f}" for w in trait.weights)
                        lines.append(
                            f"| {trait.trait_name} "
                            f"| {values_str} "
                            f"| {weights_str} "
                            f"| {trait.confidence.level.value.upper()} |"
                        )
                    lines.append("")

        # Raw sources
        if self.raw_sources:
            lines.append("## Raw Sources")
            lines.append("")
            for i, src in enumerate(self.raw_sources, 1):
                lines.append(f"{i}. **{src.title}** ({src.source_name})")
                lines.append(f"   - URL: {src.url}")
                lines.append(f"   - Query: {src.query}")
                lines.append(f"   - Snippet: {src.snippet}")
                lines.append("")

        return "\n".join(lines)
