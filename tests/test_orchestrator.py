"""Integration tests for FullPipelineOrchestrator.

Proves the full S14 orchestrator contract:
- run() executes all 6 stages sequentially: seed → research → personas → simulation → report → HTML
- PipelineResult contains valid paths to all output artifacts
- All expected files are produced with correct structure
- stop_reason and rounds_completed are populated correctly

Uses StructuredMockProvider pattern from test_round_integration.py.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.pipeline.orchestrator import FullPipelineOrchestrator, PipelineResult
from mirrorfish.pipeline.search import MockSearchProvider
from mirrorfish.providers.base import LLMResponse
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# StructuredMockProvider — extends MockProvider to handle all pipeline stages
# ---------------------------------------------------------------------------

_KEY_AGENT_IDS = ["test-entity"]
_CROWD_AGENT_IDS_PREFIX = "tech-professionals-"


def _structured_key_response(agent_id: str, round_number: int) -> str:
    """Generate a structured response for a key agent."""
    return (
        f"OPINION: Agent {agent_id} supports the proposal in round {round_number}\n"
        f"CONFIDENCE: 0.{70 + round_number}\n"
        f"REASONING: Based on analysis in round {round_number}\n"
        f"INFLUENCES: test-entity\n"
        f"SPEECH: I believe the proposal has merit"
    )


def _structured_batch_response(agent_ids: list[str], round_number: int) -> str:
    """Generate a structured batch response for crowd agents."""
    blocks: list[str] = []
    for aid in agent_ids:
        blocks.append(
            f"AGENT:{aid}\n"
            f"OPINION: Agent {aid} leans toward support in round {round_number}\n"
            f"CONFIDENCE: 0.{50 + round_number}\n"
            f"REASONING: Following key agent signals\n"
            f"INFLUENCES: test-entity\n"
            f"SPEECH: I agree with the general direction"
        )
    return "\n\n".join(blocks)


class PipelineStructuredMockProvider(MockProvider):
    """MockProvider that handles all pipeline agent_id routing.

    Routes:
    - seed_agent → valid seed JSON (default in MockProvider)
    - research_agent → valid distribution JSON (default in MockProvider)
    - persona_generator → valid persona JSON (default in MockProvider)
    - key/crowd simulation tasks → structured opinion responses
    """

    async def generate(self, task):
        """Generate structured response based on agent_id and task_type."""
        self.calls.append(task)

        work_item = task.work_item

        # Pipeline agent routing — delegate to base MockProvider for seed/research/persona
        if work_item.agent_id in ("seed_agent", "research_agent", "persona_generator"):
            # Remove ourselves from calls to avoid double-counting, then call parent
            self.calls.pop()
            return await super().generate(task)

        # Simulation phase — structured opinion responses
        if work_item.task_type == "key":
            content = _structured_key_response(work_item.agent_id, work_item.round_number)
        else:
            # Crowd batch
            agent_ids = work_item.payload.get("agent_ids", [work_item.agent_id])
            content = _structured_batch_response(agent_ids, work_item.round_number)

        return LLMResponse(
            content=content,
            model="mock-structured-v1",
            input_tokens=len(task.context.split()),
            output_tokens=len(content.split()),
            latency_ms=0.0,
            raw_response=None,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config(tmp_path):
    """SimulationConfig tuned for fast integration tests (small agent counts)."""
    return SimulationConfig(
        provider="mock",
        max_concurrency=3,
        max_rounds=3,
        key_agent_count=3,
        crowd_agent_count=3,
        crowd_batch_size=3,
        convergence_threshold=0.99,  # high threshold to avoid early stop
        convergence_rounds=5,
        output_dir=str(tmp_path),
    )


@pytest.fixture
def provider():
    """Pipeline-aware structured mock provider."""
    return PipelineStructuredMockProvider()


@pytest.fixture
def search_provider():
    """Mock search provider returning fixture results."""
    return MockSearchProvider()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_pipeline_produces_all_artifacts(config, provider, search_provider, tmp_path):
    """Full pipeline run produces seed.md, distribution-params.md, personas/, rounds/, report.md, report.html."""
    config = config.model_copy(update={"output_dir": str(tmp_path)})
    orchestrator = FullPipelineOrchestrator(config, provider, search_provider)

    result = await orchestrator.run("Should Austin, TX invest in a new public transit system?")

    # PipelineResult fields are populated
    assert isinstance(result, PipelineResult)
    assert result.rounds_completed > 0
    assert result.stop_reason is not None

    # All output files exist
    assert result.seed_path.exists(), "seed.md not created"
    assert result.dist_path.exists(), "distribution-params.md not created"
    assert result.personas_dir.exists(), "personas/ dir not created"
    assert result.rounds_dir.exists(), "rounds/ dir not created"
    assert result.report_md_path.exists(), "report.md not created"
    assert result.report_html_path.exists(), "report.html not created"


@pytest.mark.asyncio
async def test_pipeline_result_paths_correct(config, provider, search_provider, tmp_path):
    """PipelineResult paths point to correct locations relative to output_dir."""
    config = config.model_copy(update={"output_dir": str(tmp_path)})
    orchestrator = FullPipelineOrchestrator(config, provider, search_provider)

    result = await orchestrator.run("Test prompt for path verification")

    # Paths are under output_dir
    assert result.seed_path == tmp_path / "seed.md"
    assert result.dist_path == tmp_path / "distribution-params.md"
    assert result.personas_dir == tmp_path / "personas"
    assert result.rounds_dir == tmp_path / "rounds"
    assert result.report_md_path == tmp_path / "report.md"
    assert result.report_html_path == tmp_path / "report.html"


@pytest.mark.asyncio
async def test_pipeline_rounds_completed(config, provider, search_provider, tmp_path):
    """Pipeline runs the expected number of rounds (max_rounds or convergence)."""
    config = config.model_copy(update={"output_dir": str(tmp_path), "max_rounds": 3})
    orchestrator = FullPipelineOrchestrator(config, provider, search_provider)

    result = await orchestrator.run("Test prompt for round counting")

    # Should complete 3 rounds (our convergence threshold is very high)
    assert result.rounds_completed == 3
    assert result.stop_reason == "round_cap"


@pytest.mark.asyncio
async def test_pipeline_report_md_contains_sections(config, provider, search_provider, tmp_path):
    """report.md contains expected report sections."""
    config = config.model_copy(update={"output_dir": str(tmp_path)})
    orchestrator = FullPipelineOrchestrator(config, provider, search_provider)

    result = await orchestrator.run("Test prompt for report content")

    report_content = result.report_md_path.read_text()
    assert "Simulation Report" in report_content
    assert "Executive Summary" in report_content
    assert "Confidence Assessment" in report_content
    assert "Opinion Distribution" in report_content


@pytest.mark.asyncio
async def test_pipeline_html_report_valid(config, provider, search_provider, tmp_path):
    """report.html is a valid HTML document with expected structure."""
    config = config.model_copy(update={"output_dir": str(tmp_path)})
    orchestrator = FullPipelineOrchestrator(config, provider, search_provider)

    result = await orchestrator.run("Test prompt for HTML output")

    html_content = result.report_html_path.read_text()
    assert "<html" in html_content.lower()
    assert "</html>" in html_content.lower()


@pytest.mark.asyncio
async def test_pipeline_round_files_produced(config, provider, search_provider, tmp_path):
    """Round markdown files are written for each completed round."""
    config = config.model_copy(update={"output_dir": str(tmp_path), "max_rounds": 3})
    orchestrator = FullPipelineOrchestrator(config, provider, search_provider)

    result = await orchestrator.run("Test prompt for round files")

    rounds_dir = result.rounds_dir
    assert rounds_dir.exists()

    for i in range(1, 4):
        filepath = rounds_dir / f"round-{i:03d}.md"
        assert filepath.exists(), f"Missing round file: {filepath.name}"
        content = filepath.read_text()
        assert f"# Round {i}" in content


@pytest.mark.asyncio
async def test_pipeline_import_from_package(config, provider, search_provider):
    """FullPipelineOrchestrator and PipelineResult importable from mirrorfish.pipeline."""
    from mirrorfish.pipeline import FullPipelineOrchestrator, PipelineResult

    assert FullPipelineOrchestrator is not None
    assert PipelineResult is not None
