"""Pipeline subpackage — data processing pipelines."""

from mirrorfish.pipeline.credibility import (
    ConfidenceLevel,
    ConfidenceTag,
    CredibilityProtocol,
)
from mirrorfish.pipeline.distributions import (
    ArchetypeCluster,
    DistributionParams,
    TraitDistribution,
)
from mirrorfish.pipeline.extraction import EntityExtractor
from mirrorfish.pipeline.graph import RelationshipGraph
from mirrorfish.pipeline.orchestrator import FullPipelineOrchestrator, PipelineResult
from mirrorfish.pipeline.persona_gen import PersonaGenerator, PersonaParseError, PersonaResult
from mirrorfish.pipeline.research_agent import ResearchAgent, ResearchParseError
from mirrorfish.pipeline.search import MockSearchProvider, SearchProvider, SearchResult
from mirrorfish.pipeline.seed_agent import SeedAgent, SeedParseError
from mirrorfish.pipeline.seed_schema import (
    Entity,
    Relationship,
    ScenarioParameters,
    SeedDocument,
    Stake,
)

__all__ = [
    "ArchetypeCluster",
    "ConfidenceLevel",
    "ConfidenceTag",
    "CredibilityProtocol",
    "DistributionParams",
    "Entity",
    "EntityExtractor",
    "FullPipelineOrchestrator",
    "MockSearchProvider",
    "PersonaGenerator",
    "PersonaParseError",
    "PersonaResult",
    "PipelineResult",
    "Relationship",
    "RelationshipGraph",
    "ResearchAgent",
    "ResearchParseError",
    "ScenarioParameters",
    "SearchProvider",
    "SearchResult",
    "SeedAgent",
    "SeedDocument",
    "SeedParseError",
    "Stake",
    "TraitDistribution",
]
