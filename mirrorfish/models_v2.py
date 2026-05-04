"""V2 domain models for the Quorum engine.

These models support the advanced simulation features: cognitive profiles,
authority dynamics, coalition formation, Overton window tracking, and
structured agent output parsing.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AgentInterests(BaseModel):
    """Strategic interests driving an agent's behavior."""

    desired_outcome: str
    payoff: str
    threat: str
    strategic_style: Literal[
        "cooperative", "competitive", "adaptive", "contrarian", "neutral"
    ]


class CognitiveProfile(BaseModel):
    """Cognitive biases and attention parameters for an agent."""

    attention_budget: int
    motivated_reasoning: float = Field(ge=0.0, le=1.0)
    switch_threshold: float = Field(ge=0.0, le=1.0)
    loss_aversion: float = Field(ge=0.0, le=1.0)
    conformity_bias: float = Field(ge=0.0, le=1.0)
    contrarian_streak: float = Field(ge=0.0, le=1.0)


class PrivateMessage(BaseModel):
    """A private message sent between agents."""

    recipient_id: str
    content: str


class AgentAction(BaseModel):
    """A structured action an agent takes in a round."""

    type: Literal["POST", "AMPLIFY", "COUNTER", "COALITION", "REFRAME", "SILENT"]
    target_agent_id: str | None = None
    reframe_text: str | None = None


class AgentOutput(BaseModel):
    """Full structured output from an agent for a round."""

    belief: str
    public_statement: str
    private_messages: list[PrivateMessage] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    action: AgentAction


class FeedItem(BaseModel):
    """A single item in an agent's curated information feed."""

    source_agent_id: str
    content: str
    item_type: Literal["post", "amplify", "counter", "reframe", "coalition_signal"]
    round_number: int
    authority_weight: float = 0.5


class AgentFeed(BaseModel):
    """The curated feed presented to an agent each round."""

    agent_id: str
    items: list[FeedItem]
    summary: str


class CredibilityScore(BaseModel):
    """Tracks an agent's credibility components."""

    base_authority: float
    dynamic_credibility: float
    effective_authority: float


class AuthorityState(BaseModel):
    """Full authority state for an agent."""

    agent_id: str
    credibility: CredibilityScore
    consecutive_silence: int = 0
    amplification_count: int = 0
    counter_count: int = 0


class OvertonWindow(BaseModel):
    """Represents the current Overton window of acceptable positions."""

    center_position: str
    center_authority: float
    window_positions: list[str]


class CoalitionState(BaseModel):
    """Tracks a coalition of aligned agents."""

    coalition_id: str
    member_ids: list[str]
    formed_round: int
    strength: float


class RoundMetrics(BaseModel):
    """Aggregate metrics for a single simulation round."""

    round_number: int
    belief_convergence: float
    public_convergence: float
    narrative_gap: float
    coalition_stability: float
    cascade_potential: float
    information_entropy: float
    credibility_gini: float


class SimulationResult(BaseModel):
    """Complete result of a v2 simulation run."""

    topic: str
    rounds_completed: int
    stop_reason: Literal["converged", "max_rounds", "cascade", "stalemate"]
    final_metrics: RoundMetrics
    round_history: list[RoundMetrics]
    agent_trajectories: dict[str, list[AgentOutput]]
    coalition_history: list[list[CoalitionState]]
    authority_history: list[dict[str, AuthorityState]]


class GraphEdge(BaseModel):
    """A directed, typed edge in the relationship graph."""

    source_id: str
    target_id: str
    edge_type: Literal[
        "disrupts", "enables", "depends_on", "competes_with",
        "influences", "employs", "regulates"
    ]
    weight: float = 1.0
    metadata: dict = Field(default_factory=dict)
