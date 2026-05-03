"""Accuracy test for cost estimation — validates R020.

Runs a full mock simulation (5 rounds, small agent count), collects actual
total tokens from LLM responses, compares to CostEstimator prediction,
and asserts the estimate is within 20% of actual usage.
"""

from __future__ import annotations

import asyncio
import math

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.lifecycle.cost_estimator import CostEstimate, CostEstimator
from mirrorfish.lifecycle.dry_run import DryRun
from mirrorfish.models import AgentPersona
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


def _make_personas(key_count: int, crowd_count: int) -> dict[str, AgentPersona]:
    """Create test personas with realistic-length backgrounds.

    The CostEstimator assumes ~700 input tokens per key agent call. MockProvider
    counts tokens as len(text.split()), so we need personas with enough text that
    ContextBuilder produces contexts close to the estimator's template assumptions.
    """
    # Generate a realistic-length background paragraph (~80 words)
    _bg_template = (
        "A {role_type} participant in the simulation with deep expertise in urban planning, "
        "community development, and stakeholder engagement. Has lived in the area for over "
        "fifteen years and has been actively involved in local governance, neighborhood "
        "associations, and civic technology initiatives. Known for thoughtful analysis, "
        "evidence-based reasoning, and willingness to engage with opposing viewpoints. "
        "Brings both professional expertise and personal lived experience to discussions "
        "about community impact, infrastructure, and social dynamics in the local area. "
        "Participates in regular community meetings, reads local news actively, and "
        "maintains relationships with diverse groups across the political spectrum."
    )

    personas: dict[str, AgentPersona] = {}
    for i in range(key_count):
        agent_id = f"key-agent-{i:03d}"
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=f"Key Agent {i}",
            role=f"Key stakeholder and community leader {i}",
            background=_bg_template.format(role_type="key stakeholder"),
            traits=["analytical", "decisive", "community-oriented", "evidence-driven"],
        )
    for i in range(crowd_count):
        agent_id = f"crowd-agent-{i:03d}"
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=f"Crowd Agent {i}",
            role=f"Community member and local resident {i}",
            background=_bg_template.format(role_type="community member"),
            traits=["engaged", "opinionated", "locally-invested"],
        )
    return personas


def _small_config() -> SimulationConfig:
    """Small simulation config: 5 key agents, 10 crowd, 5 rounds."""
    return SimulationConfig(
        provider="mock",
        model="mock-v1",
        max_rounds=5,
        key_agent_count=5,
        crowd_agent_count=10,
        crowd_batch_size=5,
        max_concurrency=5,
        output_dir="./test_accuracy_output",
    )


# ---------------------------------------------------------------------------
# Token Tracking Simulation Runner
# ---------------------------------------------------------------------------


async def _run_simulation_collecting_tokens(
    config: SimulationConfig,
    personas: dict[str, AgentPersona],
) -> tuple[int, int]:
    """Run a full simulation and return (total_input_tokens, total_output_tokens).

    Intercepts every LLM response to accumulate actual token counts.
    """
    provider = MockProvider(model=config.model)

    # Token accumulators
    input_tokens_total = 0
    output_tokens_total = 0

    queue = GlobalQueue()
    all_ids = list(personas.keys())
    key_ids = all_ids[: config.key_agent_count]

    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state="[Accuracy test — full simulation run]",
        key_agent_ids=key_ids,
        all_agent_ids=all_ids,
    )

    pool = WorkerPool(
        config=config,
        queue=queue,
        provider=provider,
        task_resolver=context_builder.as_task_resolver(),
        result_callback=lambda wi, r: None,  # placeholder
    )

    controller = RoundController(
        config=config,
        queue=queue,
        pool=pool,
        context_builder=context_builder,
        personas=personas,
    )

    # Chain callback: collect tokens + forward to controller
    async def collecting_callback(work_item, response):
        nonlocal input_tokens_total, output_tokens_total
        input_tokens_total += response.input_tokens
        output_tokens_total += response.output_tokens
        await controller.result_callback(work_item, response)

    pool._result_callback = collecting_callback

    # Run full simulation
    await pool.start()
    try:
        for round_number in range(1, config.max_rounds + 1):
            await controller.run_round(round_number)
    finally:
        await pool.stop()

    return input_tokens_total, output_tokens_total


# ---------------------------------------------------------------------------
# Accuracy Tests (R020 Validation)
# ---------------------------------------------------------------------------


class TestCostEstimationAccuracy:
    """Validate that CostEstimator predictions are within 20% of actual token usage.

    Note: The baseline CostEstimator uses fixed template token sizes (700/300 input/output)
    designed for real LLM providers. MockProvider uses word-split counting which produces
    much smaller token counts. The DryRun calibration mechanism bridges this gap.

    R020 validation: the *calibrated* estimate (after one DryRun round) must be within 20%
    of actual full-simulation token usage.
    """

    def test_calibrated_estimate_within_20_percent_of_actual_tokens(self, tmp_path):
        """Core R020 test: DryRun-calibrated estimate is within 20% of actual total tokens."""
        config = _small_config()
        config = config.model_copy(update={"output_dir": str(tmp_path / "sim_output")})
        personas = _make_personas(
            key_count=config.key_agent_count,
            crowd_count=config.crowd_agent_count,
        )

        provider = MockProvider(model=config.model)

        # Get calibrated estimate (runs 1 round internally)
        dry_runner = DryRun(config, provider, personas)
        calibrated = asyncio.run(dry_runner.calibrate())

        assert calibrated.confidence == "calibrated"
        calibrated_total = calibrated.total_input_tokens + calibrated.total_output_tokens

        # Run actual full simulation (fresh provider)
        actual_input, actual_output = asyncio.run(
            _run_simulation_collecting_tokens(config, personas)
        )
        actual_total = actual_input + actual_output

        # Calibrated estimate should be within 20% of actual
        assert actual_total > 0
        assert calibrated_total > 0

        error_ratio = abs(calibrated_total - actual_total) / actual_total
        print(
            f"Calibrated accuracy: predicted={calibrated_total:,}, "
            f"actual={actual_total:,}, error={error_ratio:.1%}"
        )
        assert error_ratio <= 0.20, (
            f"Calibrated estimate accuracy exceeded 20% threshold: "
            f"predicted={calibrated_total:,}, actual={actual_total:,}, "
            f"error={error_ratio:.1%}"
        )

    def test_calibration_improves_baseline_accuracy(self, tmp_path):
        """Calibration should bring the estimate closer to actual than the raw baseline."""
        config = _small_config()
        config = config.model_copy(update={"output_dir": str(tmp_path / "sim_output")})
        personas = _make_personas(
            key_count=config.key_agent_count,
            crowd_count=config.crowd_agent_count,
        )

        # Get baseline estimate
        estimator = CostEstimator()
        baseline = estimator.estimate(config)
        baseline_total = baseline.total_input_tokens + baseline.total_output_tokens

        # Get calibrated estimate
        provider = MockProvider(model=config.model)
        dry_runner = DryRun(config, provider, personas)
        calibrated = asyncio.run(dry_runner.calibrate())
        calibrated_total = calibrated.total_input_tokens + calibrated.total_output_tokens

        # Run actual full simulation
        actual_input, actual_output = asyncio.run(
            _run_simulation_collecting_tokens(config, personas)
        )
        actual_total = actual_input + actual_output

        baseline_error = abs(baseline_total - actual_total) / actual_total
        calibrated_error = abs(calibrated_total - actual_total) / actual_total

        print(
            f"Baseline error={baseline_error:.1%}, "
            f"Calibrated error={calibrated_error:.1%}"
        )

        # Calibrated should be more accurate than baseline
        assert calibrated_error < baseline_error, (
            f"Calibration did not improve accuracy: "
            f"baseline_error={baseline_error:.1%}, calibrated_error={calibrated_error:.1%}"
        )

    def test_estimate_call_count_matches_actual(self, tmp_path):
        """Verify that estimated total LLM calls matches actual calls made during simulation."""
        config = _small_config()
        config = config.model_copy(update={"output_dir": str(tmp_path / "sim_output")})
        personas = _make_personas(
            key_count=config.key_agent_count,
            crowd_count=config.crowd_agent_count,
        )

        # Get prediction (excluding pipeline overhead since we only run rounds)
        estimator = CostEstimator()
        estimate = estimator.estimate(config)
        # calls_per_round * max_rounds = round-phase calls only
        predicted_round_calls = estimate.calls_per_round * config.max_rounds

        # Run actual simulation and count calls
        provider = MockProvider(model=config.model)
        queue = GlobalQueue()
        all_ids = list(personas.keys())
        key_ids = all_ids[: config.key_agent_count]

        context_builder = ContextBuilder(
            persona_registry=personas,
            world_state="[Call count test]",
            key_agent_ids=key_ids,
            all_agent_ids=all_ids,
        )

        pool = WorkerPool(
            config=config,
            queue=queue,
            provider=provider,
            task_resolver=context_builder.as_task_resolver(),
            result_callback=lambda wi, r: None,
        )

        controller = RoundController(
            config=config,
            queue=queue,
            pool=pool,
            context_builder=context_builder,
            personas=personas,
        )

        pool._result_callback = controller.result_callback

        async def _run():
            await pool.start()
            try:
                for rn in range(1, config.max_rounds + 1):
                    await controller.run_round(rn)
            finally:
                await pool.stop()

        asyncio.run(_run())
        actual_calls = len(provider.calls)

        # Call count should be exact (it's deterministic)
        assert actual_calls == predicted_round_calls, (
            f"Call count mismatch: predicted={predicted_round_calls}, actual={actual_calls}"
        )

    def test_cost_estimate_confidence_field(self):
        """Baseline estimate has confidence='estimated'."""
        config = _small_config()
        estimator = CostEstimator()
        estimate = estimator.estimate(config)
        assert estimate.confidence == "estimated"

    def test_estimate_token_breakdown_positive(self):
        """All token estimates should be positive for non-trivial configs."""
        config = _small_config()
        estimator = CostEstimator()
        estimate = estimator.estimate(config)

        assert estimate.total_input_tokens > 0
        assert estimate.total_output_tokens > 0
        assert estimate.total_calls > 0
        assert estimate.calls_per_round > 0

    def test_larger_simulation_accuracy(self, tmp_path):
        """Calibrated accuracy holds for a larger simulation (10 key agents, 30 crowd, 5 rounds)."""
        config = SimulationConfig(
            provider="mock",
            model="mock-v1",
            max_rounds=5,
            key_agent_count=10,
            crowd_agent_count=30,
            crowd_batch_size=10,
            max_concurrency=10,
            output_dir=str(tmp_path / "sim_output"),
        )
        personas = _make_personas(
            key_count=config.key_agent_count,
            crowd_count=config.crowd_agent_count,
        )

        # Get calibrated estimate
        provider = MockProvider(model=config.model)
        dry_runner = DryRun(config, provider, personas)
        calibrated = asyncio.run(dry_runner.calibrate())
        calibrated_total = calibrated.total_input_tokens + calibrated.total_output_tokens

        # Run actual
        actual_input, actual_output = asyncio.run(
            _run_simulation_collecting_tokens(config, personas)
        )
        actual_total = actual_input + actual_output

        error_ratio = abs(calibrated_total - actual_total) / actual_total
        print(f"Larger sim: calibrated={calibrated_total:,}, actual={actual_total:,}, error={error_ratio:.1%}")

        assert error_ratio <= 0.20, (
            f"Larger simulation accuracy exceeded 20%: error={error_ratio:.1%}"
        )
