"""Cost estimation for simulation runs — pure computation, no LLM calls."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

from mirrorfish.config import SimulationConfig


# ---------------------------------------------------------------------------
# Pricing tables — cost per 1M tokens (input / output)
# ---------------------------------------------------------------------------

PRICING_TABLE: dict[str, dict[str, tuple[float, float]]] = {
    # provider -> { model_pattern: (input_per_M, output_per_M) }
    "claude": {
        "claude-sonnet": (3.0, 15.0),
        "claude-haiku": (0.25, 1.25),
        "claude-opus": (15.0, 75.0),
    },
    "openai": {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4o": (2.50, 10.0),
        "gpt-4": (30.0, 60.0),
    },
    "ollama": {
        "_default": (0.0, 0.0),
    },
    "mock": {
        "_default": (0.0, 0.0),
    },
}

# Average latency per LLM call in seconds (conservative estimates)
AVG_LATENCY: dict[str, float] = {
    "claude": 3.0,
    "openai": 2.5,
    "ollama": 5.0,
    "mock": 0.01,
}

# Pipeline overhead: seed extraction, entity extraction, persona generation, etc.
PIPELINE_OVERHEAD_CALLS = 5

# Template token sizing (baseline estimates, calibrated by DryRun)
KEY_INPUT_TOKENS = 700  # system ~200 + context ~500
KEY_OUTPUT_TOKENS = 300
CROWD_BATCH_INPUT_TOKENS = 700  # system ~300 + context ~400
CROWD_BATCH_OUTPUT_TOKENS = 1000  # 10 agents × ~100 each


# ---------------------------------------------------------------------------
# CostEstimate model
# ---------------------------------------------------------------------------


class CostEstimate(BaseModel):
    """Structured cost/time estimate for a simulation run."""

    total_calls: int
    calls_per_round: int
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost_usd: float
    time_minutes: float
    provider: str
    model: str
    confidence: Literal["estimated", "calibrated"] = "estimated"

    def format_summary(self) -> str:
        """Human-readable one-line summary."""
        return (
            f"~{self.total_calls} calls, "
            f"~{self.total_input_tokens + self.total_output_tokens:,} tokens, "
            f"${self.estimated_cost_usd:.4f} USD, "
            f"~{self.time_minutes:.1f} min "
            f"({self.confidence})"
        )


# ---------------------------------------------------------------------------
# CostEstimator
# ---------------------------------------------------------------------------


class CostEstimator:
    """Deterministic cost/time estimator for simulation runs.

    All computation is pure — no LLM calls, no I/O. Accepts SimulationConfig
    and returns a CostEstimate using baseline template sizes and pricing tables.
    """

    def estimate(self, config: SimulationConfig) -> CostEstimate:
        """Compute estimated cost and time for a simulation run."""
        calls_per_round = self._calls_per_round(config)
        total_calls = calls_per_round * config.max_rounds + PIPELINE_OVERHEAD_CALLS

        # Token estimation
        key_calls_per_round = config.key_agent_count
        crowd_batches_per_round = math.ceil(
            config.crowd_agent_count / config.crowd_batch_size
        ) if config.crowd_agent_count > 0 else 0

        input_tokens_per_round = (
            key_calls_per_round * KEY_INPUT_TOKENS
            + crowd_batches_per_round * CROWD_BATCH_INPUT_TOKENS
        )
        output_tokens_per_round = (
            key_calls_per_round * KEY_OUTPUT_TOKENS
            + crowd_batches_per_round * CROWD_BATCH_OUTPUT_TOKENS
        )

        # Pipeline overhead tokens (rough estimate: same as key agent calls)
        overhead_input = PIPELINE_OVERHEAD_CALLS * KEY_INPUT_TOKENS
        overhead_output = PIPELINE_OVERHEAD_CALLS * KEY_OUTPUT_TOKENS

        total_input_tokens = input_tokens_per_round * config.max_rounds + overhead_input
        total_output_tokens = output_tokens_per_round * config.max_rounds + overhead_output

        # Cost calculation
        input_price, output_price = self._get_pricing(config.provider, config.model)
        estimated_cost_usd = (
            total_input_tokens * input_price / 1_000_000
            + total_output_tokens * output_price / 1_000_000
        )

        # Time estimation
        time_minutes = self._estimate_time(config, calls_per_round)

        return CostEstimate(
            total_calls=total_calls,
            calls_per_round=calls_per_round,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            estimated_cost_usd=estimated_cost_usd,
            time_minutes=time_minutes,
            provider=config.provider,
            model=config.model,
            confidence="estimated",
        )

    def _calls_per_round(self, config: SimulationConfig) -> int:
        """Calculate number of LLM calls per deliberation round."""
        crowd_batches = (
            math.ceil(config.crowd_agent_count / config.crowd_batch_size)
            if config.crowd_agent_count > 0
            else 0
        )
        return config.key_agent_count + crowd_batches

    def _get_pricing(self, provider: str, model: str) -> tuple[float, float]:
        """Resolve pricing (input_per_M, output_per_M) for provider/model."""
        provider_table = PRICING_TABLE.get(provider, {})

        # Try matching model prefix
        for pattern, pricing in provider_table.items():
            if pattern == "_default":
                continue
            if pattern in model:
                return pricing

        # Fall back to _default if available
        if "_default" in provider_table:
            return provider_table["_default"]

        # Unknown provider/model — assume zero (safe default for estimation)
        return (0.0, 0.0)

    def _estimate_time(self, config: SimulationConfig, calls_per_round: int) -> float:
        """Estimate wall-clock time in minutes."""
        avg_latency = AVG_LATENCY.get(config.provider, 3.0)
        concurrent_batches = math.ceil(
            calls_per_round / config.max_concurrency
        ) if config.max_concurrency > 0 else calls_per_round
        time_seconds = concurrent_batches * avg_latency * config.max_rounds
        return time_seconds / 60.0
