"""FullPipelineOrchestrator — composes all pipeline stages into a single async run().

Executes: seed → research → personas → simulation → report → HTML
in sequence, returning a PipelineResult with paths to all produced artifacts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.convergence import ConvergenceDetector
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.engine.stop_signal import StopSignal
from mirrorfish.pipeline.persona_gen import PersonaGenerator
from mirrorfish.pipeline.research_agent import ResearchAgent
from mirrorfish.pipeline.seed_agent import SeedAgent
from mirrorfish.report.html_generator import HTMLGenerator
from mirrorfish.report.report_agent import ReportAgent

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.pipeline.search import SearchProvider
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PipelineResult
# ---------------------------------------------------------------------------


class PipelineResult(BaseModel):
    """Result of a full pipeline run with paths to all produced artifacts."""

    seed_path: Path
    dist_path: Path
    personas_dir: Path
    rounds_dir: Path
    report_md_path: Path
    report_html_path: Path
    stop_reason: str | None = None
    rounds_completed: int = 0

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# FullPipelineOrchestrator
# ---------------------------------------------------------------------------


class FullPipelineOrchestrator:
    """Composes all pipeline stages into a single async run() call.

    Stages executed sequentially:
    1. SeedAgent — extract structured scenario from prompt
    2. ResearchAgent — research demographics and synthesize distributions
    3. PersonaGenerator — generate key + crowd personas
    4. Simulation — run rounds via RoundController with WorkerPool
    5. ReportAgent — generate PredictionReport from round states
    6. HTMLGenerator — render interactive HTML report

    Dependencies (provider, search_provider) are injected for testability.
    """

    def __init__(
        self,
        config: SimulationConfig,
        provider: LLMProvider,
        search_provider: SearchProvider,
    ) -> None:
        self._config = config
        self._provider = provider
        self._search_provider = search_provider

    async def run(self, prompt: str) -> PipelineResult:
        """Execute the full pipeline from prompt to HTML report.

        Args:
            prompt: User-provided scenario prompt.

        Returns:
            PipelineResult with paths to all produced artifacts.

        Raises:
            SeedParseError: If seed extraction fails.
            ResearchParseError: If research synthesis fails.
            PersonaParseError: If persona generation fails.
            ProviderError: If any LLM call fails.
        """
        output_dir = Path(self._config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Pipeline started for prompt (%.80s...)", prompt[:80])

        # Stage 1: Seed extraction
        logger.info("Stage 1/6: Seed extraction")
        seed_agent = SeedAgent(self._provider, self._config)
        seed_doc = await seed_agent.generate_from_prompt(prompt)
        seed_path = output_dir / "seed.md"

        # Stage 2: Research
        logger.info("Stage 2/6: Research")
        research_agent = ResearchAgent(self._provider, self._search_provider, self._config)
        dist_params = await research_agent.research_location(seed_doc)
        dist_path = output_dir / "distribution-params.md"

        # Stage 3: Persona generation
        logger.info("Stage 3/6: Persona generation")
        persona_gen = PersonaGenerator(self._provider, self._config)
        persona_result = await persona_gen.generate(seed_doc, dist_params)
        personas_dir = output_dir / "personas"
        persona_gen.write_output(persona_result, str(output_dir))

        # Stage 4: Simulation
        logger.info("Stage 4/6: Simulation")
        personas = persona_result.persona_registry
        all_agent_ids = list(personas.keys())
        key_agent_ids = all_agent_ids[: self._config.key_agent_count]

        queue = GlobalQueue()
        context_builder = ContextBuilder(
            persona_registry=personas,
            world_state=f"{seed_doc.title}: {seed_doc.topic}",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
        )

        convergence_detector = ConvergenceDetector(
            threshold=self._config.convergence_threshold,
            stability_rounds=self._config.convergence_rounds,
        )
        stop_signal = StopSignal(
            convergence_detector=convergence_detector,
            max_rounds=self._config.max_rounds,
        )

        # Build pool with a placeholder callback — wired below
        pool = WorkerPool(
            config=self._config,
            queue=queue,
            provider=self._provider,
            task_resolver=context_builder.as_task_resolver(),
            result_callback=lambda wi, resp: None,  # placeholder
        )

        controller = RoundController(
            config=self._config,
            queue=queue,
            pool=pool,
            context_builder=context_builder,
            personas=personas,
            stop_signal=stop_signal,
        )

        # Wire controller's result_callback into the pool
        pool._result_callback = controller.result_callback

        round_states = await controller.run_simulation()

        rounds_dir = output_dir / "rounds"
        stop_reason = controller.stop_reason
        rounds_completed = len(round_states)

        # Stage 5: Report generation
        logger.info("Stage 5/6: Report generation")
        report_agent = ReportAgent(
            round_states=round_states,
            personas=personas,
            config=self._config,
            stop_reason=stop_reason,
        )
        report = report_agent.generate_report()
        report_md = report_agent.render_markdown(report)

        report_md_path = output_dir / "report.md"
        report_md_path.write_text(f"# Simulation Report\n\n{report_md}", encoding="utf-8")

        # Stage 6: HTML report
        logger.info("Stage 6/6: HTML report generation")
        html_gen = HTMLGenerator(
            report=report,
            rounds=round_states,
            agents=personas,
        )
        report_html_path = output_dir / "report.html"
        html_gen.write(report_html_path)

        logger.info(
            "Pipeline complete: %d rounds, stop_reason=%s",
            rounds_completed,
            stop_reason,
        )

        return PipelineResult(
            seed_path=seed_path,
            dist_path=dist_path,
            personas_dir=personas_dir,
            rounds_dir=rounds_dir,
            report_md_path=report_md_path,
            report_html_path=report_html_path,
            stop_reason=stop_reason,
            rounds_completed=rounds_completed,
        )
