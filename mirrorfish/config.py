"""Simulation configuration with sensible defaults."""

from pydantic import BaseModel


class SimulationConfig(BaseModel):
    """Top-level configuration for a mirrorfish simulation run."""

    provider: str = "claude"
    model: str = "claude-sonnet-4-20250514"
    max_concurrency: int = 5
    memory_window_size: int = 5
    token_budget: int = 16000
    convergence_threshold: float = 0.35
    convergence_rounds: int = 3
    max_rounds: int = 10
    key_agent_count: int = 5
    crowd_agent_count: int = 10
    crowd_batch_size: int = 10
    event_rounds: list[int] = [5]
    event_stability_threshold: int = 3
    output_dir: str = "./simulation_output"
