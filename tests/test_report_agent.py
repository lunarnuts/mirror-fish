"""Tests for mirrorfish.report.report_agent — ReportAgent analysis and rendering."""

from __future__ import annotations

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentPersona, Opinion, RoundState
from mirrorfish.report.report_agent import ReportAgent
from mirrorfish.report.schemas import PredictionReport


# ---------------------------------------------------------------------------
# Helpers for building synthetic simulation data
# ---------------------------------------------------------------------------


def _make_persona(agent_id: str, name: str) -> AgentPersona:
    return AgentPersona(
        id=agent_id,
        name=name,
        role="analyst",
        background="test background",
        traits=["analytical"],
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


def _default_config() -> SimulationConfig:
    return SimulationConfig(max_rounds=10, convergence_threshold=0.35, convergence_rounds=3)


def _build_personas(*ids_names: tuple[str, str]) -> dict[str, AgentPersona]:
    return {aid: _make_persona(aid, name) for aid, name in ids_names}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEmptySimulation:
    """0 round_states → empty report with 0.0 confidence."""

    def test_empty_simulation(self):
        personas = _build_personas(("a1", "Alice"), ("a2", "Bob"))
        agent = ReportAgent(
            round_states=[],
            personas=personas,
            config=_default_config(),
            stop_reason="round_cap",
        )
        report = agent.generate_report()

        assert report.prediction_summary == ""
        assert report.confidence_low == 0.0
        assert report.confidence_mid == 0.0
        assert report.confidence_high == 0.0
        assert report.causal_chains == []
        assert report.divergence_points == []
        assert report.total_rounds == 0


class TestSingleRound:
    """1 round → produces prediction but no divergence (need 2+)."""

    def test_single_round(self):
        personas = _build_personas(("a1", "Alice"), ("a2", "Bob"), ("a3", "Carol"))
        opinions = {
            "a1": _make_opinion("yes", 0.9),
            "a2": _make_opinion("yes", 0.7),
            "a3": _make_opinion("no", 0.6),
        }
        round_state = _make_round(1, opinions, convergence_score=0.67)

        agent = ReportAgent(
            round_states=[round_state],
            personas=personas,
            config=_default_config(),
            stop_reason="round_cap",
        )
        report = agent.generate_report()

        assert "yes" in report.prediction_summary.lower()
        assert report.total_rounds == 1
        # Single round → no divergence points possible
        assert report.divergence_points == []


class TestConvergencePrediction:
    """5 rounds where agents gradually align on 'yes'."""

    def test_convergence_prediction(self):
        personas = _build_personas(
            ("a1", "Alice"), ("a2", "Bob"), ("a3", "Carol"),
            ("a4", "Dave"), ("a5", "Eve"),
        )

        # Round 1: mixed opinions
        # Round 2-5: progressively more 'yes'
        rounds = []
        position_evolution = [
            {"a1": "yes", "a2": "no", "a3": "maybe", "a4": "no", "a5": "yes"},
            {"a1": "yes", "a2": "yes", "a3": "maybe", "a4": "no", "a5": "yes"},
            {"a1": "yes", "a2": "yes", "a3": "yes", "a4": "no", "a5": "yes"},
            {"a1": "yes", "a2": "yes", "a3": "yes", "a4": "yes", "a5": "yes"},
            {"a1": "yes", "a2": "yes", "a3": "yes", "a4": "yes", "a5": "yes"},
        ]
        scores = [0.4, 0.6, 0.8, 1.0, 1.0]

        for i, (positions, score) in enumerate(zip(position_evolution, scores)):
            opinions = {aid: _make_opinion(pos) for aid, pos in positions.items()}
            rounds.append(_make_round(i + 1, opinions, convergence_score=score))

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="convergence",
        )
        report = agent.generate_report()

        assert "yes" in report.prediction_summary.lower()
        assert report.confidence_mid > 0.5
        assert report.stop_reason == "convergence"
        assert report.total_rounds == 5


class TestRoundCapPrediction:
    """5 rounds with no convergence → stop_reason='round_cap', lower confidence."""

    def test_round_cap_prediction(self):
        personas = _build_personas(
            ("a1", "Alice"), ("a2", "Bob"), ("a3", "Carol"),
            ("a4", "Dave"), ("a5", "Eve"),
        )

        # Never converges — persistent 3/2 split
        rounds = []
        for i in range(5):
            opinions = {
                "a1": _make_opinion("yes"),
                "a2": _make_opinion("yes"),
                "a3": _make_opinion("yes"),
                "a4": _make_opinion("no"),
                "a5": _make_opinion("no"),
            }
            rounds.append(_make_round(i + 1, opinions, convergence_score=0.6))

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="round_cap",
        )
        report = agent.generate_report()

        assert report.stop_reason == "round_cap"
        # 60% convergence → moderate confidence but not extreme
        assert 0.0 < report.confidence_mid <= 0.7


class TestCausalChainDetection:
    """Agent holds 'yes' from round 1 while others shift → appears in causal_chains."""

    def test_causal_chain_detection(self):
        personas = _build_personas(
            ("a1", "Leader"), ("a2", "Follower1"), ("a3", "Follower2"),
        )

        # a1 holds 'yes' from round 1; others shift to 'yes' by round 3
        rounds = [
            _make_round(1, {
                "a1": _make_opinion("yes", 0.9),
                "a2": _make_opinion("no", 0.6),
                "a3": _make_opinion("no", 0.5),
            }, convergence_score=0.33),
            _make_round(2, {
                "a1": _make_opinion("yes", 0.9),
                "a2": _make_opinion("yes", 0.7),
                "a3": _make_opinion("no", 0.6),
            }, convergence_score=0.67),
            _make_round(3, {
                "a1": _make_opinion("yes", 0.95),
                "a2": _make_opinion("yes", 0.8),
                "a3": _make_opinion("yes", 0.7),
            }, convergence_score=1.0),
        ]

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="convergence",
        )
        report = agent.generate_report()

        # a1 held majority position ('yes') before midpoint (round 1 < midpoint 1.5)
        chain_agent_ids = [c.agent_id for c in report.causal_chains]
        assert "a1" in chain_agent_ids
        # Verify chain data structure
        a1_chain = next(c for c in report.causal_chains if c.agent_id == "a1")
        assert a1_chain.final_position == "yes"
        assert a1_chain.agent_name == "Leader"


class TestDivergenceDetection:
    """Round 2 has 60/40 split, round 3 flips to 40/60 → divergence_point detected."""

    def test_divergence_detection(self):
        personas = _build_personas(
            ("a1", "A1"), ("a2", "A2"), ("a3", "A3"),
            ("a4", "A4"), ("a5", "A5"),
        )

        # Round 1: 3 yes, 2 no (60/40)
        # Round 2: 2 yes, 3 no (40/60) — a swap!
        rounds = [
            _make_round(1, {
                "a1": _make_opinion("yes"),
                "a2": _make_opinion("yes"),
                "a3": _make_opinion("yes"),
                "a4": _make_opinion("no"),
                "a5": _make_opinion("no"),
            }, convergence_score=0.6),
            _make_round(2, {
                "a1": _make_opinion("no"),
                "a2": _make_opinion("yes"),
                "a3": _make_opinion("no"),
                "a4": _make_opinion("no"),
                "a5": _make_opinion("no"),
            }, convergence_score=0.8),
        ]

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="round_cap",
        )
        report = agent.generate_report()

        # The 'no' cluster grew from #2 to #1 position — a swap divergence
        assert len(report.divergence_points) >= 1
        dp = report.divergence_points[0]
        assert dp.round_number == 2


class TestUnanimousOpinions:
    """All agents same position every round → convergence_score=1.0."""

    def test_unanimous_opinions(self):
        personas = _build_personas(
            ("a1", "A1"), ("a2", "A2"), ("a3", "A3"), ("a4", "A4"),
        )

        rounds = []
        for i in range(4):
            opinions = {aid: _make_opinion("yes", 0.9) for aid in personas}
            rounds.append(_make_round(i + 1, opinions, convergence_score=1.0))

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="convergence",
        )
        report = agent.generate_report()

        assert report.convergence_score == 1.0
        assert report.confidence_mid == 1.0
        # Unanimous → confidence_low == mid (spread_factor = 0)
        assert report.confidence_low == report.confidence_mid
        # No divergence possible when unanimous throughout
        assert report.divergence_points == []


class TestFullyFragmented:
    """Every agent unique position → low confidence, no divergence."""

    def test_fully_fragmented(self):
        personas = _build_personas(
            ("a1", "A1"), ("a2", "A2"), ("a3", "A3"),
            ("a4", "A4"), ("a5", "A5"),
        )

        # Every agent holds a unique position (all clusters are size 1)
        positions = ["alpha", "beta", "gamma", "delta", "epsilon"]
        rounds = []
        for i in range(3):
            opinions = {
                f"a{j+1}": _make_opinion(positions[j], 0.5)
                for j in range(5)
            }
            # Convergence score = 1/5 = 0.2 (largest cluster is 1 out of 5)
            rounds.append(_make_round(i + 1, opinions, convergence_score=0.2))

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="round_cap",
        )
        report = agent.generate_report()

        # Low confidence when fragmented
        assert report.confidence_mid <= 0.3
        # No divergence — stable static distribution with no swaps
        assert report.divergence_points == []
        # High spread_factor means wide confidence interval
        assert report.confidence_high > report.confidence_low


class TestRenderMarkdownSections:
    """Verify rendered output contains all required headings."""

    def test_render_markdown_sections(self):
        personas = _build_personas(("a1", "Alice"), ("a2", "Bob"))
        opinions = {"a1": _make_opinion("yes"), "a2": _make_opinion("no")}
        rounds = [_make_round(1, opinions, convergence_score=0.5)]

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="round_cap",
        )
        report = agent.generate_report()
        md = agent.render_markdown(report)

        required_headings = [
            "## Executive Summary",
            "## Confidence Assessment",
            "## Opinion Distribution",
            "## Key Agent Influence",
            "## Divergence Timeline",
            "## Methodology Notes",
        ]
        for heading in required_headings:
            assert heading in md, f"Missing heading: {heading}"


class TestRenderMarkdownData:
    """Verify rendered output includes prediction summary text and confidence values."""

    def test_render_markdown_data(self):
        personas = _build_personas(("a1", "Alice"), ("a2", "Bob"), ("a3", "Carol"))
        rounds = [
            _make_round(1, {
                "a1": _make_opinion("yes", 0.9),
                "a2": _make_opinion("yes", 0.8),
                "a3": _make_opinion("no", 0.5),
            }, convergence_score=0.67),
        ]

        agent = ReportAgent(
            round_states=rounds,
            personas=personas,
            config=_default_config(),
            stop_reason="convergence",
        )
        report = agent.generate_report()
        md = agent.render_markdown(report)

        # Prediction summary text should appear
        assert report.prediction_summary in md
        # Confidence values should appear
        assert f"{report.confidence_low:.3f}" in md
        assert f"{report.confidence_mid:.3f}" in md
        assert f"{report.confidence_high:.3f}" in md
        # Stop reason
        assert "convergence" in md
        # Total rounds
        assert "1" in md


class TestRenderMarkdownEmpty:
    """Empty report renders gracefully without crashing."""

    def test_render_empty(self):
        agent = ReportAgent(
            round_states=[],
            personas={},
            config=_default_config(),
            stop_reason=None,
        )
        report = agent.generate_report()
        md = agent.render_markdown(report)

        # Should still have all sections
        assert "## Executive Summary" in md
        assert "_No prediction available._" in md
        assert "## Confidence Assessment" in md
