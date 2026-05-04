"""Comprehensive tests for mirrorfish v2 domain models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mirrorfish.models_v2 import (
    AgentAction,
    AgentFeed,
    AgentInterests,
    AgentOutput,
    AuthorityState,
    CognitiveProfile,
    CoalitionState,
    CredibilityScore,
    FeedItem,
    GraphEdge,
    OvertonWindow,
    PrivateMessage,
    RoundMetrics,
    SimulationResult,
)


# ────────────────────────────── Construction ──────────────────────────────


class TestAgentInterests:
    def test_valid_construction(self):
        ai = AgentInterests(
            desired_outcome="policy change",
            payoff="increased influence",
            threat="marginalization",
            strategic_style="cooperative",
        )
        assert ai.desired_outcome == "policy change"
        assert ai.strategic_style == "cooperative"

    def test_all_strategic_styles(self):
        for style in ("cooperative", "competitive", "adaptive", "contrarian", "neutral"):
            ai = AgentInterests(
                desired_outcome="x", payoff="y", threat="z", strategic_style=style
            )
            assert ai.strategic_style == style

    def test_invalid_strategic_style(self):
        with pytest.raises(ValidationError):
            AgentInterests(
                desired_outcome="x",
                payoff="y",
                threat="z",
                strategic_style="INVALID",
            )


class TestCognitiveProfile:
    def test_valid_construction(self):
        cp = CognitiveProfile(
            attention_budget=5,
            motivated_reasoning=0.3,
            switch_threshold=0.7,
            loss_aversion=0.5,
            conformity_bias=0.6,
            contrarian_streak=0.1,
        )
        assert cp.attention_budget == 5
        assert cp.motivated_reasoning == 0.3

    def test_boundary_zero(self):
        cp = CognitiveProfile(
            attention_budget=1,
            motivated_reasoning=0.0,
            switch_threshold=0.0,
            loss_aversion=0.0,
            conformity_bias=0.0,
            contrarian_streak=0.0,
        )
        assert cp.loss_aversion == 0.0

    def test_boundary_one(self):
        cp = CognitiveProfile(
            attention_budget=10,
            motivated_reasoning=1.0,
            switch_threshold=1.0,
            loss_aversion=1.0,
            conformity_bias=1.0,
            contrarian_streak=1.0,
        )
        assert cp.conformity_bias == 1.0

    def test_out_of_range_high(self):
        with pytest.raises(ValidationError):
            CognitiveProfile(
                attention_budget=5,
                motivated_reasoning=1.5,
                switch_threshold=0.5,
                loss_aversion=0.5,
                conformity_bias=0.5,
                contrarian_streak=0.5,
            )

    def test_out_of_range_negative(self):
        with pytest.raises(ValidationError):
            CognitiveProfile(
                attention_budget=5,
                motivated_reasoning=-0.1,
                switch_threshold=0.5,
                loss_aversion=0.5,
                conformity_bias=0.5,
                contrarian_streak=0.5,
            )


class TestPrivateMessage:
    def test_valid(self):
        pm = PrivateMessage(recipient_id="agent-2", content="secret plan")
        assert pm.recipient_id == "agent-2"
        assert pm.content == "secret plan"


class TestAgentAction:
    def test_valid_post(self):
        a = AgentAction(type="POST")
        assert a.type == "POST"
        assert a.target_agent_id is None

    def test_valid_amplify_with_target(self):
        a = AgentAction(type="AMPLIFY", target_agent_id="agent-3")
        assert a.target_agent_id == "agent-3"

    def test_valid_reframe(self):
        a = AgentAction(type="REFRAME", reframe_text="new framing")
        assert a.reframe_text == "new framing"

    def test_all_types(self):
        for t in ("POST", "AMPLIFY", "COUNTER", "COALITION", "REFRAME", "SILENT"):
            a = AgentAction(type=t)
            assert a.type == t

    def test_invalid_type(self):
        with pytest.raises(ValidationError):
            AgentAction(type="INVALID")


class TestAgentOutput:
    def test_valid_minimal(self):
        ao = AgentOutput(
            belief="X is true",
            public_statement="I think X",
            confidence=0.8,
            reasoning="because evidence",
            action=AgentAction(type="POST"),
        )
        assert ao.belief == "X is true"
        assert ao.private_messages == []

    def test_with_private_messages(self):
        ao = AgentOutput(
            belief="X",
            public_statement="Y",
            confidence=0.5,
            reasoning="Z",
            action=AgentAction(type="SILENT"),
            private_messages=[
                PrivateMessage(recipient_id="a1", content="hello"),
                PrivateMessage(recipient_id="a2", content="world"),
            ],
        )
        assert len(ao.private_messages) == 2

    def test_confidence_zero(self):
        ao = AgentOutput(
            belief="unsure",
            public_statement="maybe",
            confidence=0.0,
            reasoning="no data",
            action=AgentAction(type="SILENT"),
        )
        assert ao.confidence == 0.0

    def test_confidence_one(self):
        ao = AgentOutput(
            belief="certain",
            public_statement="definitely",
            confidence=1.0,
            reasoning="strong evidence",
            action=AgentAction(type="POST"),
        )
        assert ao.confidence == 1.0

    def test_confidence_out_of_range(self):
        with pytest.raises(ValidationError):
            AgentOutput(
                belief="x",
                public_statement="y",
                confidence=1.5,
                reasoning="z",
                action=AgentAction(type="POST"),
            )

    def test_confidence_negative(self):
        with pytest.raises(ValidationError):
            AgentOutput(
                belief="x",
                public_statement="y",
                confidence=-0.1,
                reasoning="z",
                action=AgentAction(type="POST"),
            )


class TestFeedItem:
    def test_valid(self):
        fi = FeedItem(
            source_agent_id="agent-1",
            content="something happened",
            item_type="post",
            round_number=3,
        )
        assert fi.authority_weight == 0.5

    def test_all_item_types(self):
        for t in ("post", "amplify", "counter", "reframe", "coalition_signal"):
            fi = FeedItem(
                source_agent_id="a", content="c", item_type=t, round_number=1
            )
            assert fi.item_type == t

    def test_invalid_item_type(self):
        with pytest.raises(ValidationError):
            FeedItem(
                source_agent_id="a",
                content="c",
                item_type="INVALID",
                round_number=1,
            )

    def test_custom_authority_weight(self):
        fi = FeedItem(
            source_agent_id="a",
            content="c",
            item_type="post",
            round_number=1,
            authority_weight=0.9,
        )
        assert fi.authority_weight == 0.9


class TestAgentFeed:
    def test_valid_empty_items(self):
        af = AgentFeed(agent_id="agent-1", items=[], summary="nothing to report")
        assert af.items == []

    def test_with_items(self):
        item = FeedItem(
            source_agent_id="a2", content="msg", item_type="post", round_number=1
        )
        af = AgentFeed(agent_id="a1", items=[item], summary="one post")
        assert len(af.items) == 1


class TestCredibilityScore:
    def test_valid(self):
        cs = CredibilityScore(
            base_authority=0.8, dynamic_credibility=0.6, effective_authority=0.7
        )
        assert cs.effective_authority == 0.7


class TestAuthorityState:
    def test_valid_defaults(self):
        cs = CredibilityScore(
            base_authority=0.5, dynamic_credibility=0.5, effective_authority=0.5
        )
        auth = AuthorityState(agent_id="a1", credibility=cs)
        assert auth.consecutive_silence == 0
        assert auth.amplification_count == 0
        assert auth.counter_count == 0

    def test_with_counts(self):
        cs = CredibilityScore(
            base_authority=0.8, dynamic_credibility=0.9, effective_authority=0.85
        )
        auth = AuthorityState(
            agent_id="a1",
            credibility=cs,
            consecutive_silence=3,
            amplification_count=5,
            counter_count=2,
        )
        assert auth.consecutive_silence == 3


class TestOvertonWindow:
    def test_valid(self):
        ow = OvertonWindow(
            center_position="moderate",
            center_authority=0.7,
            window_positions=["left", "moderate", "right"],
        )
        assert len(ow.window_positions) == 3

    def test_empty_positions(self):
        ow = OvertonWindow(
            center_position="center", center_authority=0.5, window_positions=[]
        )
        assert ow.window_positions == []


class TestCoalitionState:
    def test_valid(self):
        cs = CoalitionState(
            coalition_id="c1",
            member_ids=["a1", "a2", "a3"],
            formed_round=2,
            strength=0.75,
        )
        assert len(cs.member_ids) == 3

    def test_empty_members(self):
        cs = CoalitionState(
            coalition_id="c1", member_ids=[], formed_round=0, strength=0.0
        )
        assert cs.member_ids == []


class TestRoundMetrics:
    def test_valid(self):
        rm = RoundMetrics(
            round_number=1,
            belief_convergence=0.3,
            public_convergence=0.4,
            narrative_gap=0.1,
            coalition_stability=0.8,
            cascade_potential=0.2,
            information_entropy=1.5,
            credibility_gini=0.3,
        )
        assert rm.round_number == 1

    def test_zero_values(self):
        rm = RoundMetrics(
            round_number=0,
            belief_convergence=0.0,
            public_convergence=0.0,
            narrative_gap=0.0,
            coalition_stability=0.0,
            cascade_potential=0.0,
            information_entropy=0.0,
            credibility_gini=0.0,
        )
        assert rm.cascade_potential == 0.0


class TestSimulationResult:
    @pytest.fixture
    def minimal_result(self):
        metrics = RoundMetrics(
            round_number=5,
            belief_convergence=0.9,
            public_convergence=0.85,
            narrative_gap=0.05,
            coalition_stability=0.95,
            cascade_potential=0.1,
            information_entropy=0.5,
            credibility_gini=0.2,
        )
        return SimulationResult(
            topic="test topic",
            rounds_completed=5,
            stop_reason="converged",
            final_metrics=metrics,
            round_history=[metrics],
            agent_trajectories={},
            coalition_history=[],
            authority_history=[],
        )

    def test_valid_construction(self, minimal_result):
        assert minimal_result.topic == "test topic"
        assert minimal_result.stop_reason == "converged"

    def test_all_stop_reasons(self, minimal_result):
        for reason in ("converged", "max_rounds", "cascade", "stalemate"):
            result = minimal_result.model_copy(update={"stop_reason": reason})
            assert result.stop_reason == reason

    def test_invalid_stop_reason(self, minimal_result):
        data = minimal_result.model_dump()
        data["stop_reason"] = "INVALID"
        with pytest.raises(ValidationError):
            SimulationResult.model_validate(data)

    def test_with_trajectories(self, minimal_result):
        ao = AgentOutput(
            belief="B",
            public_statement="P",
            confidence=0.7,
            reasoning="R",
            action=AgentAction(type="POST"),
        )
        result = minimal_result.model_copy(
            update={"agent_trajectories": {"a1": [ao, ao]}}
        )
        assert len(result.agent_trajectories["a1"]) == 2


class TestGraphEdge:
    def test_valid(self):
        ge = GraphEdge(source_id="a", target_id="b", edge_type="influences")
        assert ge.weight == 1.0
        assert ge.metadata == {}

    def test_all_edge_types(self):
        for et in (
            "disrupts", "enables", "depends_on", "competes_with",
            "influences", "employs", "regulates",
        ):
            ge = GraphEdge(source_id="x", target_id="y", edge_type=et)
            assert ge.edge_type == et

    def test_invalid_edge_type(self):
        with pytest.raises(ValidationError):
            GraphEdge(source_id="x", target_id="y", edge_type="INVALID")

    def test_custom_weight_and_metadata(self):
        ge = GraphEdge(
            source_id="a",
            target_id="b",
            edge_type="enables",
            weight=2.5,
            metadata={"reason": "structural"},
        )
        assert ge.weight == 2.5
        assert ge.metadata["reason"] == "structural"

    def test_default_metadata_isolation(self):
        """Ensure default_factory=dict produces independent instances."""
        ge1 = GraphEdge(source_id="a", target_id="b", edge_type="disrupts")
        ge2 = GraphEdge(source_id="c", target_id="d", edge_type="disrupts")
        ge1.metadata["key"] = "val"
        assert "key" not in ge2.metadata


# ────────────────────────── Serialization Round-Trips ──────────────────────────


class TestSerialization:
    def test_agent_output_roundtrip(self):
        ao = AgentOutput(
            belief="belief",
            public_statement="public",
            confidence=0.6,
            reasoning="reason",
            action=AgentAction(type="COUNTER", target_agent_id="a2"),
            private_messages=[PrivateMessage(recipient_id="a3", content="psst")],
        )
        data = ao.model_dump()
        restored = AgentOutput.model_validate(data)
        assert restored == ao
        assert restored.private_messages[0].content == "psst"

    def test_simulation_result_roundtrip(self):
        metrics = RoundMetrics(
            round_number=3,
            belief_convergence=0.5,
            public_convergence=0.6,
            narrative_gap=0.1,
            coalition_stability=0.7,
            cascade_potential=0.3,
            information_entropy=1.2,
            credibility_gini=0.25,
        )
        ao = AgentOutput(
            belief="b",
            public_statement="p",
            confidence=0.5,
            reasoning="r",
            action=AgentAction(type="SILENT"),
        )
        cs = CredibilityScore(
            base_authority=0.5, dynamic_credibility=0.6, effective_authority=0.55
        )
        auth = AuthorityState(agent_id="a1", credibility=cs, consecutive_silence=1)
        coalition = CoalitionState(
            coalition_id="c1", member_ids=["a1", "a2"], formed_round=1, strength=0.8
        )
        result = SimulationResult(
            topic="roundtrip test",
            rounds_completed=3,
            stop_reason="max_rounds",
            final_metrics=metrics,
            round_history=[metrics],
            agent_trajectories={"a1": [ao]},
            coalition_history=[[coalition]],
            authority_history=[{"a1": auth}],
        )
        data = result.model_dump()
        restored = SimulationResult.model_validate(data)
        assert restored.topic == "roundtrip test"
        assert restored.agent_trajectories["a1"][0].belief == "b"
        assert restored.coalition_history[0][0].coalition_id == "c1"
        assert restored.authority_history[0]["a1"].consecutive_silence == 1

    def test_authority_state_roundtrip(self):
        cs = CredibilityScore(
            base_authority=0.9, dynamic_credibility=0.8, effective_authority=0.85
        )
        auth = AuthorityState(
            agent_id="a1", credibility=cs, amplification_count=7
        )
        data = auth.model_dump()
        restored = AuthorityState.model_validate(data)
        assert restored == auth
