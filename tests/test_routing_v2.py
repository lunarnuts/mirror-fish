"""Tests for mirrorfish.engine.routing — trust boundary enforcement.

Heavy emphasis on NEGATIVE tests proving information isolation:
- Private messages never reach non-allies
- Beliefs never leak
- Reasoning never leaks
- SILENT agents excluded from public pool
- Feed input contains ONLY authorized data
"""

from __future__ import annotations

import pytest

from mirrorfish.engine.graph import RelationshipGraphV2
from mirrorfish.engine.routing import (
    FeedInput,
    build_feed_input,
    build_public_pool,
    route_private_messages,
)
from mirrorfish.models_v2 import (
    AgentAction,
    AgentOutput,
    AuthorityState,
    CredibilityScore,
    GraphEdge,
    PrivateMessage,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_output(
    belief: str = "my belief",
    public_statement: str = "public text",
    private_messages: list[PrivateMessage] | None = None,
    confidence: float = 0.7,
    reasoning: str = "my reasoning",
    action_type: str = "POST",
    target_agent_id: str | None = None,
) -> AgentOutput:
    """Create an AgentOutput with sensible defaults."""
    return AgentOutput(
        belief=belief,
        public_statement=public_statement,
        private_messages=private_messages or [],
        confidence=confidence,
        reasoning=reasoning,
        action=AgentAction(type=action_type, target_agent_id=target_agent_id),
    )


def _make_authority(
    agent_id: str,
    effective_authority: float = 0.5,
) -> AuthorityState:
    """Create an AuthorityState with defaults."""
    return AuthorityState(
        agent_id=agent_id,
        credibility=CredibilityScore(
            base_authority=0.5,
            dynamic_credibility=0.5,
            effective_authority=effective_authority,
        ),
    )


def _make_graph_with_allies(allies: list[tuple[str, str]]) -> RelationshipGraphV2:
    """Build a graph where the given pairs are allies (enables edges)."""
    graph = RelationshipGraphV2()
    nodes: set[str] = set()
    for a, b in allies:
        nodes.add(a)
        nodes.add(b)
    for node in sorted(nodes):
        graph.add_node(node)
    for a, b in allies:
        graph.add_edge(GraphEdge(source_id=a, target_id=b, edge_type="enables"))
    return graph


# ===========================================================================
# route_private_messages() — POSITIVE TESTS
# ===========================================================================


class TestRoutePrivateMessagesPositive:
    """Verify messages are delivered when trust conditions are met."""

    def test_ally_message_delivered(self):
        """A→B message delivered when A and B are allies."""
        graph = _make_graph_with_allies([("A", "B")])
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hello")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" in routed
        assert len(routed["B"]) == 1
        assert routed["B"][0].content == "hello"

    def test_bidirectional_allies_both_receive(self):
        """Both A→B and B→A messages delivered when allied."""
        graph = _make_graph_with_allies([("A", "B")])
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="from A")]
            ),
            "B": _make_output(
                private_messages=[PrivateMessage(recipient_id="A", content="from B")]
            ),
        }
        routed = route_private_messages(outputs, graph)
        assert routed["B"][0].content == "from A"
        assert routed["A"][0].content == "from B"

    def test_multiple_messages_to_same_recipient(self):
        """Multiple messages from same sender to same ally all delivered."""
        graph = _make_graph_with_allies([("A", "B")])
        outputs = {
            "A": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="B", content="msg1"),
                    PrivateMessage(recipient_id="B", content="msg2"),
                ]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert len(routed["B"]) == 2

    def test_employs_edge_grants_ally_status(self):
        """'employs' edge also creates alliance trust."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        graph.add_edge(GraphEdge(source_id="A", target_id="B", edge_type="employs"))
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="work")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" in routed
        assert routed["B"][0].content == "work"

    def test_messages_from_multiple_senders(self):
        """Recipient collects messages from multiple allied senders."""
        graph = _make_graph_with_allies([("A", "C"), ("B", "C")])
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="C", content="from A")]
            ),
            "B": _make_output(
                private_messages=[PrivateMessage(recipient_id="C", content="from B")]
            ),
            "C": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert len(routed["C"]) == 2


# ===========================================================================
# route_private_messages() — NEGATIVE / TRUST BOUNDARY TESTS
# ===========================================================================


class TestRoutePrivateMessagesNegative:
    """Prove that non-ally messages are NEVER delivered."""

    def test_non_ally_message_dropped(self):
        """A→C message DROPPED when A and C are NOT allies."""
        graph = _make_graph_with_allies([("A", "B")])
        graph.add_node("C")
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="C", content="secret")]
            ),
            "C": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "C" not in routed

    def test_disrupts_edge_does_not_grant_trust(self):
        """'disrupts' edge does NOT create alliance."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        graph.add_edge(GraphEdge(source_id="A", target_id="B", edge_type="disrupts"))
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed

    def test_competes_with_edge_does_not_grant_trust(self):
        """'competes_with' edge does NOT create alliance."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        graph.add_edge(
            GraphEdge(source_id="A", target_id="B", edge_type="competes_with")
        )
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed

    def test_influences_edge_does_not_grant_trust(self):
        """'influences' edge does NOT create alliance."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        graph.add_edge(
            GraphEdge(source_id="A", target_id="B", edge_type="influences")
        )
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed

    def test_regulates_edge_does_not_grant_trust(self):
        """'regulates' edge does NOT create alliance."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        graph.add_edge(
            GraphEdge(source_id="A", target_id="B", edge_type="regulates")
        )
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed

    def test_depends_on_edge_does_not_grant_trust(self):
        """'depends_on' edge does NOT create alliance."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        graph.add_edge(
            GraphEdge(source_id="A", target_id="B", edge_type="depends_on")
        )
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed

    def test_message_to_self_dropped_when_not_self_allied(self):
        """Message to self is dropped when agent has no self-alliance edge."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="A", content="self")]
            ),
        }
        routed = route_private_messages(outputs, graph)
        assert "A" not in routed

    def test_non_ally_messages_silently_dropped_no_error(self):
        """Non-ally messages are dropped without raising any exception."""
        graph = _make_graph_with_allies([("A", "B")])
        graph.add_node("C")
        graph.add_node("D")
        outputs = {
            "A": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="C", content="secret1"),
                    PrivateMessage(recipient_id="D", content="secret2"),
                ]
            ),
        }
        # Should not raise
        routed = route_private_messages(outputs, graph)
        assert "C" not in routed
        assert "D" not in routed

    def test_private_message_for_b_does_not_appear_in_c(self):
        """Message addressed to B does NOT appear in C's routed messages."""
        graph = _make_graph_with_allies([("A", "B"), ("A", "C")])
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="for B only")]
            ),
            "B": _make_output(),
            "C": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" in routed
        assert "C" not in routed


# ===========================================================================
# route_private_messages() — EDGE CASES
# ===========================================================================


class TestRoutePrivateMessagesEdgeCases:
    """Edge cases for routing."""

    def test_empty_outputs(self):
        """Empty outputs → empty routing."""
        graph = RelationshipGraphV2()
        routed = route_private_messages({}, graph)
        assert routed == {}

    def test_agent_with_no_allies_receives_nothing(self):
        """Agent with no allies receives no private messages."""
        graph = RelationshipGraphV2()
        graph.add_node("A")
        graph.add_node("B")
        # No edges → no allies
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
            "B": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed

    def test_agent_not_in_graph_sends_nothing(self):
        """Agent in outputs but without graph node → messages dropped (no allies)."""
        graph = RelationshipGraphV2()
        graph.add_node("B")
        # "A" not in graph nodes, so get_allies("A") returns empty set
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="hi")]
            ),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" not in routed


# ===========================================================================
# build_public_pool() — POSITIVE TESTS
# ===========================================================================


class TestBuildPublicPoolPositive:
    """Verify public pool contains non-SILENT statements."""

    def test_non_silent_included(self):
        """POST agents included in public pool."""
        outputs = {
            "A": _make_output(public_statement="A says", action_type="POST"),
            "B": _make_output(public_statement="B says", action_type="AMPLIFY"),
        }
        pool = build_public_pool(outputs)
        assert pool == {"A": "A says", "B": "B says"}

    def test_all_action_types_except_silent_included(self):
        """All action types except SILENT are in pool."""
        outputs = {
            "post": _make_output(action_type="POST", public_statement="1"),
            "amplify": _make_output(action_type="AMPLIFY", public_statement="2"),
            "counter": _make_output(action_type="COUNTER", public_statement="3"),
            "coalition": _make_output(action_type="COALITION", public_statement="4"),
            "reframe": _make_output(action_type="REFRAME", public_statement="5"),
        }
        pool = build_public_pool(outputs)
        assert len(pool) == 5


# ===========================================================================
# build_public_pool() — NEGATIVE TESTS
# ===========================================================================


class TestBuildPublicPoolNegative:
    """Prove SILENT agents are excluded."""

    def test_silent_excluded(self):
        """SILENT agent's public_statement excluded from pool."""
        outputs = {
            "A": _make_output(public_statement="visible", action_type="POST"),
            "B": _make_output(public_statement="invisible", action_type="SILENT"),
        }
        pool = build_public_pool(outputs)
        assert "A" in pool
        assert "B" not in pool

    def test_all_silent_empty_pool(self):
        """All agents SILENT → empty public pool."""
        outputs = {
            "A": _make_output(action_type="SILENT"),
            "B": _make_output(action_type="SILENT"),
            "C": _make_output(action_type="SILENT"),
        }
        pool = build_public_pool(outputs)
        assert pool == {}

    def test_empty_outputs_empty_pool(self):
        """Empty outputs dict → empty pool."""
        pool = build_public_pool({})
        assert pool == {}


# ===========================================================================
# build_feed_input() — POSITIVE TESTS
# ===========================================================================


class TestBuildFeedInputPositive:
    """Verify feed input assembles correct authorized data."""

    def test_public_items_from_pool(self):
        """Feed input contains all items from public pool."""
        graph = RelationshipGraphV2()
        graph.add_node("X")
        public_pool = {"A": "hello", "B": "world"}
        authority_states = {
            "A": _make_authority("A", 0.8),
            "B": _make_authority("B", 0.6),
        }
        feed = build_feed_input("X", graph, public_pool, {}, authority_states)
        assert len(feed.public_items) == 2
        sources = [item["source_agent_id"] for item in feed.public_items]
        assert "A" in sources
        assert "B" in sources

    def test_private_messages_from_routed(self):
        """Feed input contains private messages routed to this agent."""
        graph = RelationshipGraphV2()
        graph.add_node("X")
        msg = PrivateMessage(recipient_id="X", content="secret for X")
        routed = {"X": [msg]}
        feed = build_feed_input("X", graph, {}, routed, {})
        assert len(feed.private_messages) == 1
        assert feed.private_messages[0].content == "secret for X"

    def test_authority_context_all_agents(self):
        """Authority context includes all agents' effective authority."""
        graph = RelationshipGraphV2()
        graph.add_node("X")
        authority_states = {
            "A": _make_authority("A", 0.9),
            "B": _make_authority("B", 0.3),
            "X": _make_authority("X", 0.5),
        }
        feed = build_feed_input("X", graph, {}, {}, authority_states)
        assert feed.authority_context == {"A": 0.9, "B": 0.3, "X": 0.5}

    def test_agent_id_set_correctly(self):
        """FeedInput.agent_id matches the requested agent."""
        graph = RelationshipGraphV2()
        graph.add_node("X")
        feed = build_feed_input("X", graph, {}, {}, {})
        assert feed.agent_id == "X"


# ===========================================================================
# build_feed_input() — NEGATIVE / TRUST BOUNDARY TESTS
# ===========================================================================


class TestBuildFeedInputNegative:
    """Prove feed input NEVER contains unauthorized data."""

    def test_belief_never_in_feed(self):
        """Agent's belief field NEVER appears in any feed input."""
        # Construct full pipeline scenario
        graph = _make_graph_with_allies([("A", "B")])
        outputs = {
            "A": _make_output(
                belief="A's secret belief",
                public_statement="A public",
                private_messages=[
                    PrivateMessage(recipient_id="B", content="ally msg")
                ],
            ),
            "B": _make_output(belief="B's secret belief", public_statement="B public"),
        }
        public_pool = build_public_pool(outputs)
        routed = route_private_messages(outputs, graph)
        authority_states = {
            "A": _make_authority("A"),
            "B": _make_authority("B"),
        }

        # Check B's feed — should NOT contain A's belief
        feed_b = build_feed_input("B", graph, public_pool, routed, authority_states)
        feed_str = str(feed_b.model_dump())
        assert "A's secret belief" not in feed_str
        assert "B's secret belief" not in feed_str

        # Check A's feed — should NOT contain B's belief
        feed_a = build_feed_input("A", graph, public_pool, routed, authority_states)
        feed_a_str = str(feed_a.model_dump())
        assert "B's secret belief" not in feed_a_str

    def test_reasoning_never_in_feed(self):
        """Agent's reasoning field NEVER appears in any feed input."""
        graph = _make_graph_with_allies([("A", "B")])
        outputs = {
            "A": _make_output(
                reasoning="A's secret reasoning",
                public_statement="A public",
            ),
            "B": _make_output(
                reasoning="B's secret reasoning",
                public_statement="B public",
            ),
        }
        public_pool = build_public_pool(outputs)
        routed = route_private_messages(outputs, graph)
        authority_states = {
            "A": _make_authority("A"),
            "B": _make_authority("B"),
        }

        feed_b = build_feed_input("B", graph, public_pool, routed, authority_states)
        feed_str = str(feed_b.model_dump())
        assert "A's secret reasoning" not in feed_str
        assert "B's secret reasoning" not in feed_str

    def test_non_ally_private_messages_absent(self):
        """Feed input contains NO private messages from non-allies."""
        graph = _make_graph_with_allies([("A", "B")])
        graph.add_node("C")
        outputs = {
            "A": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="B", content="for ally B"),
                    PrivateMessage(recipient_id="C", content="for non-ally C"),
                ]
            ),
            "B": _make_output(),
            "C": _make_output(),
        }
        routed = route_private_messages(outputs, graph)

        # C should have no messages
        feed_c = build_feed_input("C", graph, {}, routed, {})
        assert feed_c.private_messages == []

    def test_message_for_b_not_in_c_feed(self):
        """Private message addressed to B does NOT appear in C's feed input."""
        graph = _make_graph_with_allies([("A", "B"), ("A", "C")])
        outputs = {
            "A": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="B", content="B only content")
                ]
            ),
            "B": _make_output(),
            "C": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        feed_c = build_feed_input("C", graph, {}, routed, {})
        feed_str = str(feed_c.model_dump())
        assert "B only content" not in feed_str

    def test_agent_not_in_routed_gets_empty_messages(self):
        """Agent not in routed_privates → gets empty private_messages."""
        graph = RelationshipGraphV2()
        graph.add_node("X")
        feed = build_feed_input("X", graph, {}, {}, {})
        assert feed.private_messages == []

    def test_silent_agent_statement_not_in_any_feed(self):
        """SILENT agent's statement never appears in any agent's feed."""
        graph = _make_graph_with_allies([("A", "B")])
        outputs = {
            "A": _make_output(public_statement="A public", action_type="POST"),
            "B": _make_output(
                public_statement="B invisible", action_type="SILENT"
            ),
        }
        public_pool = build_public_pool(outputs)
        feed_a = build_feed_input("A", graph, public_pool, {}, {})
        sources = [item["source_agent_id"] for item in feed_a.public_items]
        assert "B" not in sources

    def test_full_pipeline_no_leakage(self):
        """Full pipeline integration: beliefs, reasoning, non-ally privates never leak."""
        graph = _make_graph_with_allies([("A", "B")])
        graph.add_node("C")  # C has no alliance with anyone

        outputs = {
            "A": _make_output(
                belief="A TOP SECRET BELIEF",
                reasoning="A SECRET REASONING",
                public_statement="A public ok",
                private_messages=[
                    PrivateMessage(recipient_id="B", content="ally msg"),
                    PrivateMessage(recipient_id="C", content="dropped msg"),
                ],
            ),
            "B": _make_output(
                belief="B TOP SECRET BELIEF",
                reasoning="B SECRET REASONING",
                public_statement="B public ok",
            ),
            "C": _make_output(
                belief="C TOP SECRET BELIEF",
                reasoning="C SECRET REASONING",
                public_statement="C public ok",
                action_type="SILENT",
            ),
        }

        public_pool = build_public_pool(outputs)
        routed = route_private_messages(outputs, graph)
        authority_states = {
            "A": _make_authority("A", 0.9),
            "B": _make_authority("B", 0.7),
            "C": _make_authority("C", 0.3),
        }

        # Check every agent's feed for leakage
        for agent_id in ["A", "B", "C"]:
            feed = build_feed_input(
                agent_id, graph, public_pool, routed, authority_states
            )
            feed_str = str(feed.model_dump())

            # No beliefs ever appear
            assert "TOP SECRET BELIEF" not in feed_str
            # No reasoning ever appears
            assert "SECRET REASONING" not in feed_str

        # C should NOT have the dropped message
        feed_c = build_feed_input("C", graph, public_pool, routed, authority_states)
        assert feed_c.private_messages == []
        assert "dropped msg" not in str(feed_c.model_dump())

        # C (SILENT) should NOT appear in anyone's public items
        feed_a = build_feed_input("A", graph, public_pool, routed, authority_states)
        sources = [item["source_agent_id"] for item in feed_a.public_items]
        assert "C" not in sources


# ===========================================================================
# FeedInput model tests
# ===========================================================================


class TestFeedInputModel:
    """Verify FeedInput Pydantic model structure."""

    def test_correct_fields(self):
        """FeedInput has agent_id, public_items, private_messages, authority_context."""
        feed = FeedInput(
            agent_id="X",
            public_items=[{"source_agent_id": "A", "content": "hi"}],
            private_messages=[PrivateMessage(recipient_id="X", content="msg")],
            authority_context={"A": 0.8},
        )
        assert feed.agent_id == "X"
        assert len(feed.public_items) == 1
        assert len(feed.private_messages) == 1
        assert feed.authority_context == {"A": 0.8}

    def test_defaults_to_empty(self):
        """FeedInput defaults lists/dict to empty."""
        feed = FeedInput(agent_id="Y")
        assert feed.public_items == []
        assert feed.private_messages == []
        assert feed.authority_context == {}

    def test_serialization_round_trip(self):
        """FeedInput serializes and deserializes correctly."""
        feed = FeedInput(
            agent_id="Z",
            public_items=[{"source_agent_id": "A", "content": "text"}],
            private_messages=[PrivateMessage(recipient_id="Z", content="pm")],
            authority_context={"A": 0.5, "B": 0.9},
        )
        data = feed.model_dump()
        restored = FeedInput(**data)
        assert restored == feed
