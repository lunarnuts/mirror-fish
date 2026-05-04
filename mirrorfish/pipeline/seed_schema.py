"""Seed document schema — the contract downstream slices consume."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Entity(BaseModel):
    """A named entity extracted from the user prompt."""

    name: str
    type: str
    description: str
    relevance: str


class Relationship(BaseModel):
    """A directed relationship between two entities."""

    source: str
    target: str
    type: str
    description: str


class Stake(BaseModel):
    """A stake or concern affecting one or more entities."""

    description: str
    affected_entities: list[str]
    magnitude: Literal["low", "medium", "high", "critical"]


class ScenarioParameters(BaseModel):
    """High-level parameters defining the simulation scenario."""

    location: str
    domain: str
    time_horizon: str
    population_scale: Literal["local", "regional", "national", "global"]


class SeedDocument(BaseModel):
    """Complete seed document produced by the SeedAgent pipeline.

    This is the single source of truth for scenario setup consumed
    by the persona generator (S07) and the simulation engine (S08).
    """

    title: str
    topic: str
    context: str
    parameters: ScenarioParameters
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    stakes: list[Stake] = Field(default_factory=list)
    key_questions: list[str] = Field(default_factory=list)
    key_data_points: list[str] = Field(default_factory=list)
    raw_prompt: str

    def to_markdown(self) -> str:
        """Render the seed document as a Markdown string (seed.md format)."""
        lines: list[str] = []

        lines.append(f"# {self.title}")
        lines.append("")
        lines.append(f"**Topic:** {self.topic}")
        lines.append("")
        lines.append("## Context")
        lines.append("")
        lines.append(self.context)
        lines.append("")

        # Parameters
        lines.append("## Scenario Parameters")
        lines.append("")
        lines.append(f"- **Location:** {self.parameters.location}")
        lines.append(f"- **Domain:** {self.parameters.domain}")
        lines.append(f"- **Time Horizon:** {self.parameters.time_horizon}")
        lines.append(f"- **Population Scale:** {self.parameters.population_scale}")
        lines.append("")

        # Entities
        if self.entities:
            lines.append("## Entities")
            lines.append("")
            for entity in self.entities:
                lines.append(f"### {entity.name} ({entity.type})")
                lines.append("")
                lines.append(entity.description)
                lines.append("")
                lines.append(f"*Relevance:* {entity.relevance}")
                lines.append("")

        # Relationships
        if self.relationships:
            lines.append("## Relationships")
            lines.append("")
            for rel in self.relationships:
                lines.append(f"- **{rel.source}** → **{rel.target}** ({rel.type}): {rel.description}")
            lines.append("")

        # Stakes
        if self.stakes:
            lines.append("## Stakes")
            lines.append("")
            for stake in self.stakes:
                affected = ", ".join(stake.affected_entities)
                lines.append(f"- [{stake.magnitude.upper()}] {stake.description} (affects: {affected})")
            lines.append("")

        # Key Questions
        if self.key_questions:
            lines.append("## Key Questions")
            lines.append("")
            for q in self.key_questions:
                lines.append(f"1. {q}")
            lines.append("")

        # Key Data Points
        if self.key_data_points:
            lines.append("## Key Data Points")
            lines.append("")
            for dp in self.key_data_points:
                lines.append(f"- {dp}")
            lines.append("")

        # Raw Prompt
        lines.append("## Raw Prompt")
        lines.append("")
        lines.append(f"> {self.raw_prompt}")
        lines.append("")

        return "\n".join(lines)
