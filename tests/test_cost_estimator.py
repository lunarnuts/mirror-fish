"""Tests for mirrorfish.lifecycle.cost_estimator module."""

from __future__ import annotations

import math

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.cost_estimator import (
    AVG_LATENCY,
    CROWD_BATCH_INPUT_TOKENS,
    CROWD_BATCH_OUTPUT_TOKENS,
    KEY_INPUT_TOKENS,
    KEY_OUTPUT_TOKENS,
    PIPELINE_OVERHEAD_CALLS,
    PRICING_TABLE,
    CostEstimate,
    CostEstimator,
)


@pytest.fixture
def estimator() -> CostEstimator:
    return CostEstimator()


@pytest.fixture
def default_config() -> SimulationConfig:
    return SimulationConfig()


# ---------------------------------------------------------------------------
# calls_per_round calculation
# ---------------------------------------------------------------------------


class TestCallsPerRound:
    """Tests for LLM call count math."""

    def test_default_config(self, estimator: CostEstimator, default_config: SimulationConfig):
        # 15 key agents + ceil(200/10) = 15 + 20 = 35
        result = estimator._calls_per_round(default_config)
        assert result == 35

    def test_zero_crowd_agents(self, estimator: CostEstimator):
        config = SimulationConfig(key_agent_count=5, crowd_agent_count=0)
        assert estimator._calls_per_round(config) == 5

    def test_crowd_not_divisible_by_batch(self, estimator: CostEstimator):
        # ceil(7/3) = 3 batches
        config = SimulationConfig(key_agent_count=2, crowd_agent_count=7, crowd_batch_size=3)
        assert estimator._calls_per_round(config) == 2 + 3  # 5

    def test_crowd_exactly_divisible(self, estimator: CostEstimator):
        config = SimulationConfig(key_agent_count=3, crowd_agent_count=30, crowd_batch_size=10)
        assert estimator._calls_per_round(config) == 3 + 3  # 6

    def test_zero_key_agents(self, estimator: CostEstimator):
        config = SimulationConfig(key_agent_count=0, crowd_agent_count=50, crowd_batch_size=10)
        assert estimator._calls_per_round(config) == 5


# ---------------------------------------------------------------------------
# Total calls
# ---------------------------------------------------------------------------


class TestTotalCalls:
    """Tests for total call calculation including pipeline overhead."""

    def test_total_calls_formula(self, estimator: CostEstimator):
        config = SimulationConfig(
            key_agent_count=5,
            crowd_agent_count=20,
            crowd_batch_size=10,
            max_rounds=10,
        )
        calls_per_round = 5 + 2  # 7
        expected = calls_per_round * 10 + PIPELINE_OVERHEAD_CALLS
        result = estimator.estimate(config)
        assert result.total_calls == expected
        assert result.calls_per_round == calls_per_round

    def test_zero_agents_pipeline_only(self, estimator: CostEstimator):
        config = SimulationConfig(key_agent_count=0, crowd_agent_count=0, max_rounds=5)
        result = estimator.estimate(config)
        assert result.total_calls == PIPELINE_OVERHEAD_CALLS
        assert result.calls_per_round == 0


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------


class TestTokenEstimation:
    """Tests for input/output token estimation."""

    def test_default_token_counts(self, estimator: CostEstimator):
        config = SimulationConfig(
            key_agent_count=2,
            crowd_agent_count=10,
            crowd_batch_size=10,
            max_rounds=1,
        )
        result = estimator.estimate(config)

        # Per round: 2*700 + 1*700 = 2100 input, 2*300 + 1*1000 = 1600 output
        # Plus overhead: 5*700=3500 input, 5*300=1500 output
        expected_input = 2 * KEY_INPUT_TOKENS + 1 * CROWD_BATCH_INPUT_TOKENS + PIPELINE_OVERHEAD_CALLS * KEY_INPUT_TOKENS
        expected_output = 2 * KEY_OUTPUT_TOKENS + 1 * CROWD_BATCH_OUTPUT_TOKENS + PIPELINE_OVERHEAD_CALLS * KEY_OUTPUT_TOKENS
        assert result.total_input_tokens == expected_input
        assert result.total_output_tokens == expected_output

    def test_tokens_scale_with_rounds(self, estimator: CostEstimator):
        config_1 = SimulationConfig(key_agent_count=3, crowd_agent_count=0, max_rounds=1)
        config_5 = SimulationConfig(key_agent_count=3, crowd_agent_count=0, max_rounds=5)
        r1 = estimator.estimate(config_1)
        r5 = estimator.estimate(config_5)

        # Tokens from rounds should scale 5x; overhead stays constant
        overhead_input = PIPELINE_OVERHEAD_CALLS * KEY_INPUT_TOKENS
        round_input_1 = r1.total_input_tokens - overhead_input
        round_input_5 = r5.total_input_tokens - overhead_input
        assert round_input_5 == round_input_1 * 5


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------


class TestPricing:
    """Tests for pricing table lookup and cost calculation."""

    def test_claude_sonnet_pricing(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="claude",
            model="claude-sonnet-4-20250514",
            key_agent_count=1,
            crowd_agent_count=0,
            max_rounds=1,
        )
        result = estimator.estimate(config)
        # input: (1*700 + 5*700) = 4200 tokens at $3/M = $0.0126
        # output: (1*300 + 5*300) = 1800 tokens at $15/M = $0.027
        expected = 4200 * 3.0 / 1_000_000 + 1800 * 15.0 / 1_000_000
        assert abs(result.estimated_cost_usd - expected) < 1e-10

    def test_openai_gpt4o_mini_pricing(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="openai",
            model="gpt-4o-mini",
            key_agent_count=1,
            crowd_agent_count=0,
            max_rounds=1,
        )
        result = estimator.estimate(config)
        expected = 4200 * 0.15 / 1_000_000 + 1800 * 0.60 / 1_000_000
        assert abs(result.estimated_cost_usd - expected) < 1e-10

    def test_ollama_is_free(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="ollama",
            model="llama3.1:8b",
            key_agent_count=15,
            crowd_agent_count=200,
            max_rounds=50,
        )
        result = estimator.estimate(config)
        assert result.estimated_cost_usd == 0.0

    def test_mock_provider_is_free(self, estimator: CostEstimator):
        config = SimulationConfig(provider="mock", model="mock-model")
        result = estimator.estimate(config)
        assert result.estimated_cost_usd == 0.0

    def test_unknown_provider_defaults_to_zero(self, estimator: CostEstimator):
        config = SimulationConfig(provider="unknown_provider", model="some-model")
        result = estimator.estimate(config)
        assert result.estimated_cost_usd == 0.0


# ---------------------------------------------------------------------------
# Time estimation
# ---------------------------------------------------------------------------


class TestTimeEstimation:
    """Tests for wall-clock time estimation."""

    def test_time_with_concurrency(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="claude",
            key_agent_count=10,
            crowd_agent_count=0,
            max_rounds=2,
            max_concurrency=5,
        )
        # calls_per_round = 10, concurrency=5 → 2 batches per round
        # time = (2 batches * 3.0s * 2 rounds) / 60 = 0.2 min
        result = estimator.estimate(config)
        expected_minutes = (math.ceil(10 / 5) * 3.0 * 2) / 60.0
        assert abs(result.time_minutes - expected_minutes) < 1e-10

    def test_time_single_concurrency(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="openai",
            key_agent_count=3,
            crowd_agent_count=0,
            max_rounds=1,
            max_concurrency=1,
        )
        # calls_per_round = 3, concurrency=1 → 3 serial batches
        # time = (3 * 2.5s * 1) / 60
        result = estimator.estimate(config)
        expected_minutes = (3 * 2.5 * 1) / 60.0
        assert abs(result.time_minutes - expected_minutes) < 1e-10

    def test_mock_provider_fast(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="mock",
            key_agent_count=15,
            crowd_agent_count=200,
            max_rounds=50,
            max_concurrency=5,
        )
        result = estimator.estimate(config)
        # Mock latency is 0.01s — should be near-instant
        assert result.time_minutes < 1.0


# ---------------------------------------------------------------------------
# CostEstimate model
# ---------------------------------------------------------------------------


class TestCostEstimateModel:
    """Tests for the CostEstimate Pydantic model."""

    def test_confidence_default(self, estimator: CostEstimator, default_config: SimulationConfig):
        result = estimator.estimate(default_config)
        assert result.confidence == "estimated"

    def test_format_summary_contains_key_info(self, estimator: CostEstimator):
        config = SimulationConfig(
            provider="claude",
            model="claude-sonnet-4-20250514",
            key_agent_count=5,
            crowd_agent_count=50,
            max_rounds=10,
        )
        result = estimator.estimate(config)
        summary = result.format_summary()
        assert "calls" in summary
        assert "tokens" in summary
        assert "$" in summary
        assert "min" in summary
        assert "estimated" in summary

    def test_calibrated_confidence_allowed(self):
        estimate = CostEstimate(
            total_calls=100,
            calls_per_round=10,
            total_input_tokens=5000,
            total_output_tokens=3000,
            estimated_cost_usd=0.05,
            time_minutes=2.0,
            provider="claude",
            model="claude-sonnet-4-20250514",
            confidence="calibrated",
        )
        assert estimate.confidence == "calibrated"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge case tests for robustness."""

    def test_single_agent_single_round(self, estimator: CostEstimator):
        config = SimulationConfig(
            key_agent_count=1,
            crowd_agent_count=0,
            max_rounds=1,
        )
        result = estimator.estimate(config)
        assert result.total_calls == 1 + PIPELINE_OVERHEAD_CALLS
        assert result.calls_per_round == 1

    def test_large_crowd_small_batch(self, estimator: CostEstimator):
        config = SimulationConfig(
            key_agent_count=0,
            crowd_agent_count=1000,
            crowd_batch_size=5,
            max_rounds=1,
        )
        result = estimator.estimate(config)
        # ceil(1000/5) = 200 batches per round
        assert result.calls_per_round == 200

    def test_crowd_batch_size_larger_than_crowd(self, estimator: CostEstimator):
        config = SimulationConfig(
            key_agent_count=2,
            crowd_agent_count=3,
            crowd_batch_size=10,
            max_rounds=1,
        )
        result = estimator.estimate(config)
        # ceil(3/10) = 1 batch
        assert result.calls_per_round == 3  # 2 key + 1 crowd batch
