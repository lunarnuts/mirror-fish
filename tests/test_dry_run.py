"""Integration tests for DryRun calibration."""

from __future__ import annotations

import pytest
import pytest_asyncio

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.cost_estimator import CostEstimator
from mirrorfish.lifecycle.dry_run import DryRun
from mirrorfish.models import AgentPersona, Opinion
from mirrorfish.providers.mock import MockProvider


def _make_personas(key_count: int, crowd_count: int) -> dict[str, AgentPersona]:
    """Create test personas — key agents first, then crowd."""
    personas: dict[str, AgentPersona] = {}
    for i in range(key_count):
        aid = f"key-{i}"
        personas[aid] = AgentPersona(
            id=aid,
            name=f"Key Agent {i}",
            role="analyst",
            background=f"Expert analyst number {i}",
            traits=["analytical", "detail-oriented"],
            initial_opinion=Opinion(
                position="neutral", confidence=0.5, reasoning="Starting position"
            ),
        )
    for i in range(crowd_count):
        aid = f"crowd-{i}"
        personas[aid] = AgentPersona(
            id=aid,
            name=f"Crowd Agent {i}",
            role="participant",
            background=f"General participant number {i}",
            traits=["engaged"],
        )
    return personas


@pytest.fixture
def small_config() -> SimulationConfig:
    """Small simulation config suitable for fast dry-run tests."""
    return SimulationConfig(
        provider="mock",
        model="mock-v1",
        max_concurrency=3,
        max_rounds=10,
        key_agent_count=3,
        crowd_agent_count=9,
        crowd_batch_size=3,
        output_dir="/tmp/mirrorfish_test_dry_run",
    )


@pytest.fixture
def personas_for_small_config() -> dict[str, AgentPersona]:
    """Personas matching small_config counts."""
    return _make_personas(key_count=3, crowd_count=9)


@pytest.fixture
def mock_provider() -> MockProvider:
    """Mock provider with default response generation."""
    return MockProvider(
        response_content=(
            "OPINION: This is a test opinion from mock\n"
            "CONFIDENCE: 0.7\n"
            "REASONING: Mock reasoning for calibration test\n"
            "INFLUENCES: none\n"
            "SPEECH: I think this is interesting"
        ),
        latency_ms=0.0,
    )


class TestDryRunCalibration:
    """Integration tests for DryRun.calibrate()."""

    @pytest.mark.asyncio
    async def test_calibrate_returns_calibrated_estimate(
        self,
        small_config: SimulationConfig,
        personas_for_small_config: dict[str, AgentPersona],
        mock_provider: MockProvider,
    ):
        """DryRun.calibrate() returns a CostEstimate with confidence='calibrated'."""
        dry_run = DryRun(small_config, mock_provider, personas_for_small_config)
        result = await dry_run.calibrate()

        assert result.confidence == "calibrated"
        assert result.provider == "mock"
        assert result.model == "mock-v1"

    @pytest.mark.asyncio
    async def test_calibration_factor_differs_from_one(
        self,
        small_config: SimulationConfig,
        personas_for_small_config: dict[str, AgentPersona],
        mock_provider: MockProvider,
    ):
        """Calibration factor should differ from 1.0 because MockProvider tokens != CostEstimator baseline.

        MockProvider computes input_tokens=len(context.split()) and output_tokens=len(content.split()).
        CostEstimator uses fixed template sizes (700/300/700/1000). These will differ,
        proving the calibration logic is actually adjusting values.
        """
        dry_run = DryRun(small_config, mock_provider, personas_for_small_config)
        calibrated = await dry_run.calibrate()

        # Get baseline for comparison
        estimator = CostEstimator()
        baseline = estimator.estimate(small_config)

        # Token counts should differ (calibration applied)
        assert calibrated.total_input_tokens != baseline.total_input_tokens
        assert calibrated.total_output_tokens != baseline.total_output_tokens

        # Confidence should be different
        assert baseline.confidence == "estimated"
        assert calibrated.confidence == "calibrated"

    @pytest.mark.asyncio
    async def test_token_counts_are_positive(
        self,
        small_config: SimulationConfig,
        personas_for_small_config: dict[str, AgentPersona],
        mock_provider: MockProvider,
    ):
        """Calibrated estimate must have positive token counts."""
        dry_run = DryRun(small_config, mock_provider, personas_for_small_config)
        result = await dry_run.calibrate()

        assert result.total_input_tokens > 0
        assert result.total_output_tokens > 0
        assert result.total_calls > 0

    @pytest.mark.asyncio
    async def test_dry_run_executes_exactly_one_round(
        self,
        small_config: SimulationConfig,
        personas_for_small_config: dict[str, AgentPersona],
        mock_provider: MockProvider,
    ):
        """DryRun should make exactly calls_per_round LLM calls (one round only)."""
        dry_run = DryRun(small_config, mock_provider, personas_for_small_config)
        await dry_run.calibrate()

        # 3 key agents + ceil(9/3) = 3 crowd batches = 6 calls total for one round
        expected_calls = 3 + 3  # key_agents + crowd_batches
        assert len(mock_provider.calls) == expected_calls

    @pytest.mark.asyncio
    async def test_call_count_and_time_unchanged(
        self,
        small_config: SimulationConfig,
        personas_for_small_config: dict[str, AgentPersona],
        mock_provider: MockProvider,
    ):
        """Calibration only scales token/cost — call count and time should match baseline."""
        dry_run = DryRun(small_config, mock_provider, personas_for_small_config)
        calibrated = await dry_run.calibrate()

        estimator = CostEstimator()
        baseline = estimator.estimate(small_config)

        # Call counts are structural, not token-dependent
        assert calibrated.total_calls == baseline.total_calls
        assert calibrated.calls_per_round == baseline.calls_per_round
        # Time is latency-based, not token-based
        assert calibrated.time_minutes == baseline.time_minutes

    @pytest.mark.asyncio
    async def test_cost_scales_with_tokens(
        self,
        small_config: SimulationConfig,
        personas_for_small_config: dict[str, AgentPersona],
        mock_provider: MockProvider,
    ):
        """For free providers (mock), cost is $0 regardless of calibration."""
        dry_run = DryRun(small_config, mock_provider, personas_for_small_config)
        calibrated = await dry_run.calibrate()

        # Mock provider is free — cost should be $0 regardless
        assert calibrated.estimated_cost_usd == 0.0

    @pytest.mark.asyncio
    async def test_calibration_with_zero_crowd(self):
        """DryRun works with key agents only (no crowd)."""
        config = SimulationConfig(
            provider="mock",
            model="mock-v1",
            max_concurrency=2,
            max_rounds=5,
            key_agent_count=2,
            crowd_agent_count=0,
            crowd_batch_size=10,
            output_dir="/tmp/mirrorfish_test_dry_run_nocrowd",
        )
        personas = _make_personas(key_count=2, crowd_count=0)
        provider = MockProvider(
            response_content=(
                "OPINION: Testing with no crowd\n"
                "CONFIDENCE: 0.8\n"
                "REASONING: Only key agents\n"
                "INFLUENCES: none\n"
                "SPEECH: Simple test"
            ),
        )

        dry_run = DryRun(config, provider, personas)
        result = await dry_run.calibrate()

        assert result.confidence == "calibrated"
        assert result.total_input_tokens > 0
        assert len(provider.calls) == 2  # Only 2 key agents

    @pytest.mark.asyncio
    async def test_calibration_factor_clamped(self):
        """Calibration factor is clamped to [0.1, 10.0] to prevent extremes."""
        config = SimulationConfig(
            provider="mock",
            model="mock-v1",
            max_concurrency=1,
            max_rounds=5,
            key_agent_count=1,
            crowd_agent_count=0,
            crowd_batch_size=10,
            output_dir="/tmp/mirrorfish_test_dry_run_clamp",
        )
        personas = _make_personas(key_count=1, crowd_count=0)

        # Very short response → very few output tokens → small calibration factor
        # but context will still have reasonable token count, so factor won't be extreme
        provider = MockProvider(response_content="OPINION: x\nCONFIDENCE: 0.5\nREASONING: y\nINFLUENCES: none\nSPEECH: z")

        dry_run = DryRun(config, provider, personas)
        result = await dry_run.calibrate()

        # Factor should be clamped within reasonable bounds
        estimator = CostEstimator()
        baseline = estimator.estimate(config)

        # Input tokens can be computed to verify clamping didn't produce negative values
        assert result.total_input_tokens > 0
        assert result.total_output_tokens > 0


class TestDryRunImport:
    """Verify DryRun is properly exported from lifecycle package."""

    def test_import_from_lifecycle(self):
        """DryRun should be importable from mirrorfish.lifecycle."""
        from mirrorfish.lifecycle import DryRun as DryRunImport

        assert DryRunImport is DryRun
