"""Tests for mirrorfish.report.html_generator — HTMLGenerator rendering."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from mirrorfish.models import AgentPersona, Opinion, RoundState
from mirrorfish.report.html_generator import HTMLGenerator
from mirrorfish.report.schemas import (
    CausalChain,
    DivergencePoint,
    PredictionReport,
)


# ---------------------------------------------------------------------------
# Helpers — same patterns as tests/test_report_agent.py
# ---------------------------------------------------------------------------


def _make_persona(
    agent_id: str, name: str, role: str = "analyst", initial_opinion: Opinion | None = None
) -> AgentPersona:
    return AgentPersona(
        id=agent_id,
        name=name,
        role=role,
        background="test background",
        traits=["analytical", "detail-oriented"],
        initial_opinion=initial_opinion,
    )


def _make_opinion(position: str, confidence: float = 0.8) -> Opinion:
    return Opinion(position=position, confidence=confidence, reasoning="test reasoning")


def _make_round(
    round_number: int,
    opinions: dict[str, Opinion],
    convergence_score: float | None = None,
) -> RoundState:
    return RoundState(
        round_number=round_number,
        completed_tasks=len(opinions),
        total_tasks=len(opinions),
        opinions=opinions,
        convergence_score=convergence_score,
    )


def _build_personas(*ids_names: tuple[str, str]) -> dict[str, AgentPersona]:
    return {aid: _make_persona(aid, name) for aid, name in ids_names}


def _default_report(
    *,
    prediction_summary: str = "Test prediction: likely yes",
    confidence_low: float = 0.3,
    confidence_mid: float = 0.7,
    confidence_high: float = 0.9,
    causal_chains: list[CausalChain] | None = None,
    divergence_points: list[DivergencePoint] | None = None,
    opinion_distribution: dict[str, int] | None = None,
) -> PredictionReport:
    return PredictionReport(
        prediction_summary=prediction_summary,
        confidence_low=confidence_low,
        confidence_mid=confidence_mid,
        confidence_high=confidence_high,
        causal_chains=causal_chains or [],
        divergence_points=divergence_points or [],
        total_rounds=3,
        stop_reason="convergence",
        convergence_score=0.85,
        opinion_distribution=opinion_distribution or {"yes": 4, "no": 1},
        generated_at="2026-05-04T00:00:00Z",
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def personas() -> dict[str, AgentPersona]:
    return _build_personas(("a1", "Alice"), ("a2", "Bob"), ("a3", "Carol"))


@pytest.fixture
def rounds() -> list[RoundState]:
    return [
        _make_round(
            1,
            {
                "a1": _make_opinion("yes", 0.7),
                "a2": _make_opinion("no", 0.6),
                "a3": _make_opinion("maybe", 0.5),
            },
            convergence_score=0.3,
        ),
        _make_round(
            2,
            {
                "a1": _make_opinion("yes", 0.8),
                "a2": _make_opinion("yes", 0.7),
                "a3": _make_opinion("no", 0.6),
            },
            convergence_score=0.6,
        ),
        _make_round(
            3,
            {
                "a1": _make_opinion("yes", 0.9),
                "a2": _make_opinion("yes", 0.85),
                "a3": _make_opinion("yes", 0.75),
            },
            convergence_score=0.9,
        ),
    ]


@pytest.fixture
def report_with_chains() -> PredictionReport:
    return _default_report(
        causal_chains=[
            CausalChain(
                agent_id="a1",
                agent_name="Alice",
                influence_path=["yes", "yes", "yes"],
                final_position="yes",
                confidence_trend=[0.7, 0.8, 0.9],
            ),
            CausalChain(
                agent_id="a2",
                agent_name="Bob",
                influence_path=["no", "yes", "yes"],
                final_position="yes",
                confidence_trend=[0.6, 0.7, 0.85],
            ),
        ],
        divergence_points=[
            DivergencePoint(
                round_number=1,
                position_a="yes",
                position_b="no",
                agent_count_a=1,
                agent_count_b=2,
                resolution="converged to yes",
            ),
        ],
    )


@pytest.fixture
def generator(
    report_with_chains: PredictionReport,
    rounds: list[RoundState],
    personas: dict[str, AgentPersona],
) -> HTMLGenerator:
    return HTMLGenerator(report=report_with_chains, rounds=rounds, agents=personas)


# ---------------------------------------------------------------------------
# Tests: Instantiation
# ---------------------------------------------------------------------------


class TestInstantiation:
    """HTMLGenerator can be instantiated with valid simulation data."""

    def test_init_stores_report(self, generator: HTMLGenerator, report_with_chains: PredictionReport):
        assert generator.report is report_with_chains

    def test_init_stores_rounds(self, generator: HTMLGenerator, rounds: list[RoundState]):
        assert generator.rounds is rounds

    def test_init_stores_agents(self, generator: HTMLGenerator, personas: dict[str, AgentPersona]):
        assert generator.agents is personas


# ---------------------------------------------------------------------------
# Tests: render() structural elements
# ---------------------------------------------------------------------------


class TestRenderStructure:
    """render() produces valid HTML with expected structural elements."""

    def test_doctype_present(self, generator: HTMLGenerator):
        html = generator.render()
        assert html.strip().startswith("<!DOCTYPE html>")

    def test_chart_js_cdn_script(self, generator: HTMLGenerator):
        html = generator.render()
        assert "cdn.jsdelivr.net/npm/chart.js" in html

    def test_opinion_chart_canvas(self, generator: HTMLGenerator):
        html = generator.render()
        assert 'id="opinionChart"' in html
        assert "<canvas" in html

    def test_distribution_chart_canvas(self, generator: HTMLGenerator):
        html = generator.render()
        assert 'id="distributionChart"' in html

    def test_agent_search_input(self, generator: HTMLGenerator):
        html = generator.render()
        assert 'id="agentSearch"' in html

    def test_agent_table(self, generator: HTMLGenerator):
        html = generator.render()
        assert 'id="agentTable"' in html
        assert "agent-table" in html


# ---------------------------------------------------------------------------
# Tests: render() includes report data
# ---------------------------------------------------------------------------


class TestRenderData:
    """render() includes actual report data in the output."""

    def test_prediction_summary_in_html(self, generator: HTMLGenerator):
        html = generator.render()
        assert "Test prediction: likely yes" in html

    def test_confidence_values_in_html(self, generator: HTMLGenerator):
        html = generator.render()
        # Confidence values appear in the confidence gauges section
        assert "0.7" in html  # confidence_mid
        assert "0.3" in html  # confidence_low
        assert "0.9" in html  # confidence_high

    def test_opinion_distribution_in_html(self, generator: HTMLGenerator):
        html = generator.render()
        # Distribution entries appear in the JSON data
        assert '"yes"' in html
        assert '"no"' in html

    def test_causal_chain_agent_names(self, generator: HTMLGenerator):
        html = generator.render()
        assert "Alice" in html
        assert "Bob" in html

    def test_divergence_point_round(self, generator: HTMLGenerator):
        html = generator.render()
        # Divergence point data is serialized in the report JSON
        assert "converged to yes" in html

    def test_agent_roles_in_table(self, generator: HTMLGenerator):
        html = generator.render()
        assert "analyst" in html

    def test_agent_traits_in_data(self, generator: HTMLGenerator):
        html = generator.render()
        assert "analytical" in html


# ---------------------------------------------------------------------------
# Tests: write() creates file on disk
# ---------------------------------------------------------------------------


class TestWrite:
    """write() creates a file with the rendered content."""

    def test_write_creates_file(self, generator: HTMLGenerator):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "output.html"
            result = generator.write(path)
            assert result == path
            assert path.exists()

    def test_write_content_matches_render(self, generator: HTMLGenerator):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "output.html"
            generator.write(path)
            content = path.read_text(encoding="utf-8")
            assert content == generator.render()

    def test_write_creates_parent_directories(self, generator: HTMLGenerator):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "deep" / "report.html"
            result = generator.write(path)
            assert result == path
            assert path.exists()


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases: empty data produces valid HTML without errors."""

    def test_empty_rounds_produces_valid_html(self, personas: dict[str, AgentPersona]):
        report = _default_report()
        gen = HTMLGenerator(report=report, rounds=[], agents=personas)
        html = gen.render()
        assert "<!DOCTYPE html>" in html
        assert "chart.js" in html

    def test_empty_personas_produces_valid_html(self, rounds: list[RoundState]):
        report = _default_report()
        gen = HTMLGenerator(report=report, rounds=rounds, agents={})
        html = gen.render()
        assert "<!DOCTYPE html>" in html
        assert "0 agents" in html

    def test_empty_causal_chains_render_gracefully(
        self, rounds: list[RoundState], personas: dict[str, AgentPersona]
    ):
        report = _default_report(causal_chains=[])
        gen = HTMLGenerator(report=report, rounds=rounds, agents=personas)
        html = gen.render()
        assert "<!DOCTYPE html>" in html
        # Should still have structure even with empty chains
        assert 'id="opinionChart"' in html

    def test_empty_divergence_points_render_gracefully(
        self, rounds: list[RoundState], personas: dict[str, AgentPersona]
    ):
        report = _default_report(divergence_points=[])
        gen = HTMLGenerator(report=report, rounds=rounds, agents=personas)
        html = gen.render()
        assert "<!DOCTYPE html>" in html
        assert 'id="distributionChart"' in html

    def test_single_round_no_interaction_timeline(self, personas: dict[str, AgentPersona]):
        """With only one round, no opinion changes can be detected."""
        single_round = [
            _make_round(1, {"a1": _make_opinion("yes", 0.9), "a2": _make_opinion("no", 0.5)})
        ]
        report = _default_report()
        gen = HTMLGenerator(report=report, rounds=single_round, agents=personas)
        html = gen.render()
        assert "<!DOCTYPE html>" in html


# ---------------------------------------------------------------------------
# Tests: Data preparation internals
# ---------------------------------------------------------------------------


class TestDataPreparation:
    """Internal data preparation methods produce correct structures."""

    def test_opinion_evolution_length_matches_rounds(self, generator: HTMLGenerator):
        evolution = generator._prepare_opinion_evolution()
        assert len(evolution) == 3

    def test_opinion_evolution_round_numbers(self, generator: HTMLGenerator):
        evolution = generator._prepare_opinion_evolution()
        assert [e["round"] for e in evolution] == [1, 2, 3]

    def test_agent_data_includes_final_positions(self, generator: HTMLGenerator):
        agents = generator._prepare_agent_data()
        # All agents converged to "yes" in round 3
        for agent in agents:
            assert agent["final_position"] == "yes"

    def test_interaction_timeline_detects_changes(self, generator: HTMLGenerator):
        timeline = generator._prepare_interaction_timeline()
        # Bob changed from "no" to "yes" in round 2, Carol from "maybe" to "no" in round 2
        # Carol from "no" to "yes" in round 3
        assert len(timeline) >= 2
        agent_ids = [e["agent_id"] for e in timeline]
        assert "a2" in agent_ids  # Bob changed position
        assert "a3" in agent_ids  # Carol changed position
