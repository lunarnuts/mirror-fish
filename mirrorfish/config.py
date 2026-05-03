"""Simulation configuration with sensible defaults."""

from pydantic import BaseModel


class SimulationConfig(BaseModel):
    """Top-level configuration for a mirrorfish simulation run."""

    provider: str = "claude"
    model: str = "claude-sonnet-4-20250514"
    max_concurrency: int = 5
    memory_window_size: int = 5
    token_budget: int = 4000
    convergence_threshold: float = 0.35
    convergence_rounds: int = 3
    max_rounds: int = 50
    key_agent_count: int = 15
    crowd_agent_count: int = 200
    crowd_batch_size: int = 10
    output_dir: str = "./simulation_output"
