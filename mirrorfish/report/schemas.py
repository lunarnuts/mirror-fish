"""Prediction report dataclasses — structured output from simulation analysis."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CausalChain:
    """Tracks how an agent's position evolved through simulation rounds."""

    agent_id: str
    agent_name: str
    influence_path: list[str]  # positions across rounds
    final_position: str
    confidence_trend: list[float]


@dataclass
class DivergencePoint:
    """Records a point where agent opinions split into distinct clusters."""

    round_number: int
    position_a: str
    position_b: str
    agent_count_a: int
    agent_count_b: int
    resolution: str


@dataclass
class ScenarioResult:
    """Outcome of a single scenario variant run."""

    scenario_id: str
    hypothesis: str
    outcome: str
    convergence_achieved: bool
    final_distribution: dict[str, int]


@dataclass
class PredictionReport:
    """Complete structured output from a mirrorfish simulation analysis."""

    prediction_summary: str
    confidence_low: float
    confidence_mid: float
    confidence_high: float
    causal_chains: list[CausalChain]
    divergence_points: list[DivergencePoint]
    scenario_results: list[ScenarioResult] = field(default_factory=list)
    total_rounds: int = 0
    stop_reason: str = ""
    convergence_score: float = 0.0
    opinion_distribution: dict[str, int] = field(default_factory=dict)
    simulation_config: dict = field(default_factory=dict)
    generated_at: str = ""
