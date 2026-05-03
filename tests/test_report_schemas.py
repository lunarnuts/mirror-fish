"""Tests for mirrorfish.report.schemas — PredictionReport and related dataclasses."""

from __future__ import annotations

from mirrorfish.report.schemas import (
    CausalChain,
    DivergencePoint,
    PredictionReport,
    ScenarioResult,
)


class TestCausalChain:
    def test_instantiation(self):
        chain = CausalChain(
            agent_id="agent_001",
            agent_name="Alice",
            influence_path=["yes", "yes", "yes"],
            final_position="yes",
            confidence_trend=[0.6, 0.7, 0.9],
        )
        assert chain.agent_id == "agent_001"
        assert chain.agent_name == "Alice"
        assert chain.influence_path == ["yes", "yes", "yes"]
        assert chain.final_position == "yes"
        assert chain.confidence_trend == [0.6, 0.7, 0.9]


class TestDivergencePoint:
    def test_instantiation(self):
        dp = DivergencePoint(
            round_number=3,
            position_a="yes",
            position_b="no",
            agent_count_a=4,
            agent_count_b=3,
            resolution="cluster_swap",
        )
        assert dp.round_number == 3
        assert dp.position_a == "yes"
        assert dp.position_b == "no"
        assert dp.agent_count_a == 4
        assert dp.agent_count_b == 3
        assert dp.resolution == "cluster_swap"


class TestScenarioResult:
    def test_instantiation(self):
        sr = ScenarioResult(
            scenario_id="s1",
            hypothesis="Testing if X causes Y",
            outcome="X indeed causes Y with 80% confidence",
            convergence_achieved=True,
            final_distribution={"yes": 5, "no": 2},
        )
        assert sr.scenario_id == "s1"
        assert sr.convergence_achieved is True
        assert sr.final_distribution == {"yes": 5, "no": 2}


class TestPredictionReport:
    def test_full_instantiation(self):
        chain = CausalChain(
            agent_id="a1",
            agent_name="Lead",
            influence_path=["yes"],
            final_position="yes",
            confidence_trend=[0.9],
        )
        dp = DivergencePoint(
            round_number=2,
            position_a="yes",
            position_b="no",
            agent_count_a=3,
            agent_count_b=2,
            resolution="cluster_swap",
        )
        report = PredictionReport(
            prediction_summary="Prediction: 'yes'",
            confidence_low=0.5,
            confidence_mid=0.7,
            confidence_high=0.9,
            causal_chains=[chain],
            divergence_points=[dp],
            scenario_results=[],
            total_rounds=5,
            stop_reason="convergence",
            convergence_score=0.85,
            opinion_distribution={"yes": 5, "no": 2},
            simulation_config={"model": "test"},
            generated_at="2026-01-01T00:00:00Z",
        )
        assert report.prediction_summary == "Prediction: 'yes'"
        assert report.confidence_mid == 0.7
        assert len(report.causal_chains) == 1
        assert len(report.divergence_points) == 1
        assert report.total_rounds == 5
        assert report.stop_reason == "convergence"

    def test_default_values(self):
        """scenario_results, opinion_distribution default to empty; total_rounds to 0."""
        report = PredictionReport(
            prediction_summary="test",
            confidence_low=0.0,
            confidence_mid=0.0,
            confidence_high=0.0,
            causal_chains=[],
            divergence_points=[],
        )
        assert report.scenario_results == []
        assert report.total_rounds == 0
        assert report.stop_reason == ""
        assert report.convergence_score == 0.0
        assert report.opinion_distribution == {}
        assert report.simulation_config == {}
        assert report.generated_at == ""

    def test_mutable_defaults_not_shared(self):
        """Each instance gets independent mutable default containers."""
        r1 = PredictionReport(
            prediction_summary="a",
            confidence_low=0.0,
            confidence_mid=0.0,
            confidence_high=0.0,
            causal_chains=[],
            divergence_points=[],
        )
        r2 = PredictionReport(
            prediction_summary="b",
            confidence_low=0.0,
            confidence_mid=0.0,
            confidence_high=0.0,
            causal_chains=[],
            divergence_points=[],
        )
        r1.scenario_results.append(
            ScenarioResult(
                scenario_id="x",
                hypothesis="h",
                outcome="o",
                convergence_achieved=False,
                final_distribution={},
            )
        )
        assert r2.scenario_results == []
        r1.opinion_distribution["yes"] = 5
        assert r2.opinion_distribution == {}
