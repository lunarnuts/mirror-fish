"""DryRun calibration — executes one simulation round to empirically measure token usage.

Runs a single round with the real provider, collects actual token counts from
LLMResponse objects, and applies a calibration factor to the CostEstimator's
baseline estimate to produce a high-accuracy 'calibrated' CostEstimate.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.lifecycle.cost_estimator import CostEstimate, CostEstimator

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.models import AgentPersona, WorkItem
    from mirrorfish.providers.base import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class DryRun:
    """Calibrates cost estimates by executing one real simulation round.

    Runs a single round through the full engine pipeline (queue, pool,
    context builder, provider) and measures actual token usage. Compares
    empirical averages to the CostEstimator's baseline to compute a
    calibration factor, then returns a scaled CostEstimate with
    confidence='calibrated'.

    Usage::

        dry_run = DryRun(config, provider, personas)
        calibrated_estimate = await dry_run.calibrate()
    """

    def __init__(
        self,
        config: SimulationConfig,
        provider: LLMProvider,
        personas: dict[str, AgentPersona],
    ) -> None:
        self._config = config
        self._provider = provider
        self._personas = personas

        # Token accumulators — filled during the dry run round
        self._input_tokens: list[int] = []
        self._output_tokens: list[int] = []

    async def calibrate(self) -> CostEstimate:
        """Execute one round and return a calibrated cost estimate.

        Steps:
        1. Set up engine components (queue, pool, context builder, controller)
        2. Run exactly 1 round via RoundController.run_round(1)
        3. Collect actual token counts from each LLM response
        4. Compute calibration factor = actual_avg / estimated_avg
        5. Return scaled CostEstimate with confidence='calibrated'

        Returns:
            CostEstimate with confidence='calibrated' and empirically-scaled values.
        """
        logger.info("DryRun: starting calibration round")

        # Get baseline estimate
        estimator = CostEstimator()
        baseline = estimator.estimate(self._config)

        # Set up engine components
        queue = GlobalQueue()

        # Build persona registry and agent ID lists
        all_ids = list(self._personas.keys())
        key_ids = all_ids[: self._config.key_agent_count]

        context_builder = ContextBuilder(
            persona_registry=self._personas,
            world_state="[DryRun calibration — single round execution]",
            key_agent_ids=key_ids,
            all_agent_ids=all_ids,
        )

        # Create pool with our intercepting result callback
        pool = WorkerPool(
            config=self._config,
            queue=queue,
            provider=self._provider,
            task_resolver=context_builder.as_task_resolver(),
            result_callback=self._intercept_callback,
        )

        # Create round controller — pass our intercepting callback
        controller = RoundController(
            config=self._config,
            queue=queue,
            pool=pool,
            context_builder=context_builder,
            personas=self._personas,
        )

        # Override the pool's result_callback to chain: intercept tokens + controller callback
        pool._result_callback = self._make_chained_callback(controller.result_callback)

        # Run one round
        await pool.start()
        try:
            await controller.run_round(round_number=1)
        finally:
            await pool.stop()

        # Compute calibration factor
        calibration_factor = self._compute_calibration_factor(baseline)

        logger.info(
            "DryRun: calibration complete — factor=%.3f, samples=%d",
            calibration_factor,
            len(self._input_tokens),
        )

        # Scale baseline by calibration factor
        calibrated = CostEstimate(
            total_calls=baseline.total_calls,
            calls_per_round=baseline.calls_per_round,
            total_input_tokens=int(baseline.total_input_tokens * calibration_factor),
            total_output_tokens=int(baseline.total_output_tokens * calibration_factor),
            estimated_cost_usd=baseline.estimated_cost_usd * calibration_factor,
            time_minutes=baseline.time_minutes,  # Time is latency-based, not token-based
            provider=baseline.provider,
            model=baseline.model,
            confidence="calibrated",
        )

        return calibrated

    def _make_chained_callback(self, controller_callback):
        """Create a callback that intercepts tokens AND forwards to the controller."""

        async def chained(work_item: WorkItem, response: LLMResponse) -> None:
            # Intercept token counts
            self._input_tokens.append(response.input_tokens)
            self._output_tokens.append(response.output_tokens)
            # Forward to controller for round synchronization
            await controller_callback(work_item, response)

        return chained

    async def _intercept_callback(self, work_item: WorkItem, response: LLMResponse) -> None:
        """Placeholder callback — replaced by chained callback during calibrate()."""
        self._input_tokens.append(response.input_tokens)
        self._output_tokens.append(response.output_tokens)

    def _compute_calibration_factor(self, baseline: CostEstimate) -> float:
        """Compute ratio of actual average tokens to estimated average tokens.

        Returns:
            Calibration factor (actual / estimated). Clamped to [0.1, 10.0]
            to prevent extreme outliers from producing unreasonable estimates.
        """
        if not self._input_tokens:
            logger.warning("DryRun: no token data collected — using factor 1.0")
            return 1.0

        # Actual averages from the dry run
        actual_total_input = sum(self._input_tokens)
        actual_total_output = sum(self._output_tokens)
        actual_total = actual_total_input + actual_total_output

        # Estimated per-round tokens from the baseline
        # baseline.total_input_tokens includes pipeline overhead, so compute per-round portion
        estimated_per_round_input = (
            baseline.total_input_tokens
            - 5 * 700  # subtract pipeline overhead (PIPELINE_OVERHEAD_CALLS * KEY_INPUT_TOKENS)
        ) / max(self._config.max_rounds, 1)
        estimated_per_round_output = (
            baseline.total_output_tokens
            - 5 * 300  # subtract pipeline overhead
        ) / max(self._config.max_rounds, 1)
        estimated_total_per_round = estimated_per_round_input + estimated_per_round_output

        if estimated_total_per_round <= 0:
            logger.warning("DryRun: estimated per-round tokens <= 0 — using factor 1.0")
            return 1.0

        factor = actual_total / estimated_total_per_round

        # Clamp to prevent extreme estimates
        clamped = max(0.1, min(10.0, factor))
        if clamped != factor:
            logger.warning(
                "DryRun: calibration factor %.3f clamped to %.3f",
                factor,
                clamped,
            )

        return clamped
