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

    # v2 fields (inactive unless v2_enabled=True)
    v2_enabled: bool = False
    feed_model: str = ""  # empty = use main model
    feed_attention_budget: int = 5
    feed_history_window: int = 3
    min_rounds: int = 3  # before stop conditions fire
    credibility_amplify_boost: float = 0.05
    credibility_counter_penalty: float = 0.03
    credibility_silence_decay: float = 0.02
    credibility_consistency_bonus: float = 0.04
    overton_authority_threshold: float = 0.7
    coalition_formation_rounds: int = 2
    coalition_dissolve_rounds: int = 2
