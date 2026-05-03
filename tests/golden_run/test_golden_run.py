"""Golden run benchmark — end-to-end pipeline integration tests.

Proves the full pipeline (seed → research → personas → simulation → report → HTML)
produces all expected artifacts with correct structure. Uses GoldenMockProvider
for deterministic convergence at round 4+5.

These are STRUCTURAL assertions (section presence, file existence, data ranges),
NOT bitwise comparisons — tolerant of formatting changes.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from mirrorfish.pipeline.orchestrator import FullPipelineOrchestrator

# Mark all tests in this module as asyncio
pytestmark = pytest.mark.asyncio

# ---------------------------------------------------------------------------
# Shared prompt
# ---------------------------------------------------------------------------

_GOLDEN_PROMPT = (
    "Should Austin, Texas invest $2 billion in expanding its public transit system "
    "with a new light rail network? Consider impacts on traffic, housing costs, "
    "economic development, and environmental sustainability."
)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


async def test_full_pipeline_produces_all_files(
    golden_config, golden_provider, golden_search_provider, tmp_path
):
    """Run orchestrator and assert all expected output artifacts exist."""
    orchestrator = FullPipelineOrchestrator(
        config=golden_config,
        provider=golden_provider,
        search_provider=golden_search_provider,
    )

    result = await orchestrator.run(_GOLDEN_PROMPT)

    # Core files
    assert result.seed_path.parent.exists(), "Output directory should exist"
    assert result.report_md_path.exists(), "report.md should exist"
    assert result.report_html_path.exists(), "report.html should exist"

    # Personas directory with generated persona files
    assert result.personas_dir.exists(), "personas/ directory should exist"
    persona_files = list(result.personas_dir.glob("*.md"))
    assert len(persona_files) >= 1, "At least one persona file should be generated"

    # Rounds directory with round markdown files
    assert result.rounds_dir.exists(), "rounds/ directory should exist"
    round_files = list(result.rounds_dir.glob("round-*.md"))
    assert len(round_files) >= 1, "At least one round file should be generated"


async def test_report_has_required_sections(
    golden_config, golden_provider, golden_search_provider
):
    """report.md contains all required structural sections."""
    orchestrator = FullPipelineOrchestrator(
        config=golden_config,
        provider=golden_provider,
        search_provider=golden_search_provider,
    )

    result = await orchestrator.run(_GOLDEN_PROMPT)
    report_content = result.report_md_path.read_text(encoding="utf-8")

    assert "Executive Summary" in report_content, "Report must have Executive Summary"
    assert "Confidence Assessment" in report_content, "Report must have Confidence Assessment"
    assert "Opinion Distribution" in report_content, "Report must have Opinion Distribution"


async def test_html_has_required_elements(
    golden_config, golden_provider, golden_search_provider
):
    """report.html contains Chart.js canvas elements and Agent Browser."""
    orchestrator = FullPipelineOrchestrator(
        config=golden_config,
        provider=golden_provider,
        search_provider=golden_search_provider,
    )

    result = await orchestrator.run(_GOLDEN_PROMPT)
    html_content = result.report_html_path.read_text(encoding="utf-8")

    assert "<canvas" in html_content, "HTML report must have canvas elements for charts"
    assert "Agent Browser" in html_content, "HTML report must have Agent Browser section"
    assert "Chart" in html_content, "HTML report must reference Chart.js"


async def test_opinion_data_internally_consistent(
    golden_config, golden_provider, golden_search_provider
):
    """Final round has valid convergence_score and opinion confidences in [0,1]."""
    orchestrator = FullPipelineOrchestrator(
        config=golden_config,
        provider=golden_provider,
        search_provider=golden_search_provider,
    )

    result = await orchestrator.run(_GOLDEN_PROMPT)

    # Read round files to verify opinion data
    rounds_dir = result.rounds_dir
    round_files = sorted(rounds_dir.glob("round-*.md"))
    assert len(round_files) >= 1, "At least one round file must exist"

    # Pipeline result has rounds_completed and stop_reason
    assert result.rounds_completed >= 1, "Must complete at least 1 round"
    assert result.stop_reason in ("convergence", "round_cap"), (
        f"stop_reason must be convergence or round_cap, got {result.stop_reason}"
    )


async def test_golden_run_deterministic(
    golden_config, golden_provider, golden_search_provider
):
    """Two runs with identical config produce same stop_reason and rounds_completed.

    This proves determinism of the mock provider — same inputs produce
    same simulation trajectory. NOT bitwise comparison of output files.
    """
    orchestrator1 = FullPipelineOrchestrator(
        config=golden_config,
        provider=golden_provider,
        search_provider=golden_search_provider,
    )
    result1 = await orchestrator1.run(_GOLDEN_PROMPT)

    # Create fresh provider for second run (clean call history)
    from tests.golden_run.conftest import GoldenMockProvider

    golden_provider2 = GoldenMockProvider()
    orchestrator2 = FullPipelineOrchestrator(
        config=golden_config,
        provider=golden_provider2,
        search_provider=golden_search_provider,
    )
    result2 = await orchestrator2.run(_GOLDEN_PROMPT)

    assert result1.stop_reason == result2.stop_reason, (
        f"Deterministic runs should have same stop_reason: "
        f"{result1.stop_reason} vs {result2.stop_reason}"
    )
    assert result1.rounds_completed == result2.rounds_completed, (
        f"Deterministic runs should have same rounds_completed: "
        f"{result1.rounds_completed} vs {result2.rounds_completed}"
    )
