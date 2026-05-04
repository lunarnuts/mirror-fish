"""Integration tests — end-to-end routing isolation proof.

These tests exercise the full graph→outputs→route→feed pipeline to prove
that trust boundaries hold under multi-agent scenarios:

1. Private messages reach ONLY allies (never adversaries or semi-trusted)
2. Beliefs and reasoning NEVER leak to any agent
3. SILENT agents are excluded from the public pool (but can still
   receive/send private messages to allies)
4. Serialization round-trip produces identical routing results
"""

from __future__ import annotations

import pytest

from mirrorfish.engine import (
    FeedInput,
    RelationshipGraphV2,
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
# Helpers
# ---------------------------------------------------------------------------


def _make_output(
    *,
    belief: str = "default belief",
    public_statement: str = "default public statement",
    private_messages: list[PrivateMessage] | None = None,
    confidence: float = 0.7,
    reasoning: str = "default reasoning",
    action_type: str = "POST",
    target_agent_id: str | None = None,
) -> AgentOutput:
    return AgentOutput(
        belief=belief,
        public_statement=public_statement,
        private_messages=private_messages or [],
        confidence=confidence,
        reasoning=reasoning,
        action=AgentAction(type=action_type, target_agent_id=target_agent_id),
    )


def _make_authority(agent_id: str, effective_authority: float = 0.5) -> AuthorityState:
    return AuthorityState(
        agent_id=agent_id,
        credibility=CredibilityScore(
            base_authority=0.5,
            dynamic_credibility=0.5,
            effective_authority=effective_authority,
        ),
    )


def _build_4agent_graph() -> RelationshipGraphV2:
    """4-agent network:
    - A enables B (allies)
    - C competes_with D (adversaries, NOT allies)
    - A depends_on C (semi-trusted, NOT allies)
    """
    graph = RelationshipGraphV2()
    for agent in ("A", "B", "C", "D"):
        graph.add_node(agent)
    graph.add_edge(GraphEdge(source_id="A", target_id="B", edge_type="enables"))
    graph.add_edge(GraphEdge(source_id="C", target_id="D", edge_type="competes_with"))
    graph.add_edge(GraphEdge(source_id="A", target_id="C", edge_type="depends_on"))
    return graph


# ===========================================================================
# Scenario 1: 4-agent network with mixed alliances
# ===========================================================================


class TestFourAgentNetwork:
    """Full-flow test with 4 agents and mixed relationship types."""

    def test_private_to_ally_delivered(self):
        """A→B private message delivered (A and B are allies via enables)."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="B", content="secret from A")]
            ),
            "B": _make_output(),
            "C": _make_output(),
            "D": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "B" in routed
        assert routed["B"][0].content == "secret from A"

    def test_private_to_non_ally_dropped(self):
        """A→C private message dropped (depends_on is NOT an ally edge)."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(
                private_messages=[PrivateMessage(recipient_id="C", content="attempt")]
            ),
            "B": _make_output(),
            "C": _make_output(),
            "D": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "C" not in routed

    def test_adversary_private_dropped(self):
        """C→D private message dropped (competes_with is NOT an ally edge)."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(),
            "B": _make_output(),
            "C": _make_output(
                private_messages=[PrivateMessage(recipient_id="D", content="threat")]
            ),
            "D": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        assert "D" not in routed

    def test_full_flow_feed_isolation(self):
        """Build full graph → outputs → route → feed — each agent gets ONLY authorized data."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(
                belief="A's secret belief",
                public_statement="A says hello",
                private_messages=[
                    PrivateMessage(recipient_id="B", content="A whispers to B"),
                    PrivateMessage(recipient_id="C", content="A tries to whisper to C"),
                ],
            ),
            "B": _make_output(
                belief="B's secret belief",
                public_statement="B says world",
                private_messages=[
                    PrivateMessage(recipient_id="A", content="B whispers to A"),
                ],
            ),
            "C": _make_output(
                belief="C's secret belief",
                public_statement="C says stuff",
                private_messages=[
                    PrivateMessage(recipient_id="D", content="C tries D"),
                ],
            ),
            "D": _make_output(
                belief="D's secret belief",
                public_statement="D says things",
                action_type="SILENT",
            ),
        }
        authority_states = {
            aid: _make_authority(aid) for aid in ("A", "B", "C", "D")
        }

        # Execute full pipeline
        routed = route_private_messages(outputs, graph)
        public_pool = build_public_pool(outputs)
        feeds = {
            aid: build_feed_input(aid, graph, public_pool, routed, authority_states)
            for aid in ("A", "B", "C", "D")
        }

        # B gets A's private message
        assert len(feeds["B"].private_messages) == 1
        assert feeds["B"].private_messages[0].content == "A whispers to B"

        # A gets B's private message (allies are bidirectional via enables)
        assert len(feeds["A"].private_messages) == 1
        assert feeds["A"].private_messages[0].content == "B whispers to A"

        # C does NOT get A's attempted private (depends_on ≠ ally)
        assert len(feeds["C"].private_messages) == 0

        # D does NOT get C's private (competes_with ≠ ally)
        assert len(feeds["D"].private_messages) == 0

        # D is SILENT → not in public pool → not in anyone's feed public_items
        assert "D" not in public_pool
        for aid in ("A", "B", "C", "D"):
            for item in feeds[aid].public_items:
                assert item["source_agent_id"] != "D"

        # A, B, C are in public pool (all non-SILENT)
        assert set(public_pool.keys()) == {"A", "B", "C"}


# ===========================================================================
# Scenario 2: Information isolation proof
# ===========================================================================


class TestInformationIsolation:
    """Prove beliefs and reasoning NEVER leak through the routing layer."""

    def test_beliefs_never_leak(self):
        """No agent's FeedInput contains another agent's belief text."""
        graph = _build_4agent_graph()
        secret_belief = "I secretly think the moon is made of cheese"
        outputs = {
            "A": _make_output(belief=secret_belief, public_statement="A says normal"),
            "B": _make_output(belief="B private thought", public_statement="B says normal"),
            "C": _make_output(belief="C private thought", public_statement="C says normal"),
            "D": _make_output(belief="D private thought", public_statement="D says normal"),
        }
        authority_states = {aid: _make_authority(aid) for aid in ("A", "B", "C", "D")}

        routed = route_private_messages(outputs, graph)
        public_pool = build_public_pool(outputs)

        # Check every agent's feed for belief leakage
        for receiver_id in ("A", "B", "C", "D"):
            feed = build_feed_input(
                receiver_id, graph, public_pool, routed, authority_states
            )
            feed_str = str(feed.model_dump())

            # No OTHER agent's belief appears anywhere in the feed
            for sender_id in ("A", "B", "C", "D"):
                if sender_id == receiver_id:
                    continue
                sender_belief = outputs[sender_id].belief
                assert sender_belief not in feed_str, (
                    f"Agent {receiver_id}'s feed contains {sender_id}'s belief: "
                    f"{sender_belief!r}"
                )

    def test_reasoning_never_leaks(self):
        """No agent's FeedInput contains another agent's reasoning text."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(
                reasoning="A's internal chain of thought",
                public_statement="A public",
            ),
            "B": _make_output(
                reasoning="B's internal chain of thought",
                public_statement="B public",
            ),
            "C": _make_output(reasoning="C reasoning", public_statement="C public"),
            "D": _make_output(reasoning="D reasoning", public_statement="D public"),
        }
        authority_states = {aid: _make_authority(aid) for aid in ("A", "B", "C", "D")}

        routed = route_private_messages(outputs, graph)
        public_pool = build_public_pool(outputs)

        for receiver_id in ("A", "B", "C", "D"):
            feed = build_feed_input(
                receiver_id, graph, public_pool, routed, authority_states
            )
            feed_str = str(feed.model_dump())

            for sender_id in ("A", "B", "C", "D"):
                if sender_id == receiver_id:
                    continue
                sender_reasoning = outputs[sender_id].reasoning
                assert sender_reasoning not in feed_str, (
                    f"Agent {receiver_id}'s feed contains {sender_id}'s reasoning"
                )

    def test_public_statement_visible_non_ally_private_not(self):
        """Public statements are visible to everyone; private messages are NOT."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(
                public_statement="I publicly say Y",
                private_messages=[
                    PrivateMessage(recipient_id="B", content="secret for B only")
                ],
            ),
            "B": _make_output(public_statement="B public"),
            "C": _make_output(public_statement="C public"),
            "D": _make_output(public_statement="D public"),
        }
        authority_states = {aid: _make_authority(aid) for aid in ("A", "B", "C", "D")}

        routed = route_private_messages(outputs, graph)
        public_pool = build_public_pool(outputs)

        # C sees A's public statement
        feed_c = build_feed_input("C", graph, public_pool, routed, authority_states)
        public_sources = [item["source_agent_id"] for item in feed_c.public_items]
        assert "A" in public_sources

        # C does NOT see A's private message to B
        feed_c_str = str(feed_c.model_dump())
        assert "secret for B only" not in feed_c_str


# ===========================================================================
# Scenario 3: SILENT agent exclusion
# ===========================================================================


class TestSilentAgentExclusion:
    """SILENT agents excluded from public pool but can still route privates to allies."""

    def test_silent_excluded_from_public_pool(self):
        """SILENT agent D's public statement not in pool."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(public_statement="A visible"),
            "B": _make_output(public_statement="B visible"),
            "C": _make_output(public_statement="C visible"),
            "D": _make_output(public_statement="D invisible", action_type="SILENT"),
        }
        pool = build_public_pool(outputs)
        assert set(pool.keys()) == {"A", "B", "C"}
        assert "D invisible" not in pool.values()

    def test_silent_agent_private_messages_still_route_to_allies(self):
        """A SILENT agent can still send private messages to its allies."""
        # Create a graph where D has an ally (E)
        graph = RelationshipGraphV2()
        for agent in ("A", "B", "C", "D", "E"):
            graph.add_node(agent)
        graph.add_edge(GraphEdge(source_id="D", target_id="E", edge_type="enables"))

        outputs = {
            "A": _make_output(),
            "B": _make_output(),
            "C": _make_output(),
            "D": _make_output(
                action_type="SILENT",
                private_messages=[
                    PrivateMessage(recipient_id="E", content="D whispers to E")
                ],
            ),
            "E": _make_output(),
        }
        routed = route_private_messages(outputs, graph)
        # E receives D's private message despite D being SILENT
        assert "E" in routed
        assert routed["E"][0].content == "D whispers to E"

    def test_silent_agent_receives_private_from_ally(self):
        """A SILENT agent can receive private messages from its allies."""
        graph = RelationshipGraphV2()
        for agent in ("A", "D"):
            graph.add_node(agent)
        # A enables D → they are allies
        graph.add_edge(GraphEdge(source_id="A", target_id="D", edge_type="enables"))

        outputs = {
            "A": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="D", content="hello silent D")
                ]
            ),
            "D": _make_output(action_type="SILENT"),
        }
        routed = route_private_messages(outputs, graph)
        assert "D" in routed
        assert routed["D"][0].content == "hello silent D"


# ===========================================================================
# Scenario 4: Serialization round-trip
# ===========================================================================


class TestSerializationRoundTrip:
    """Graph serialization produces identical routing results."""

    def test_roundtrip_preserves_routing(self):
        """to_dict() → from_dict() produces identical routing outcomes."""
        graph = _build_4agent_graph()
        outputs = {
            "A": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="B", content="secret"),
                    PrivateMessage(recipient_id="C", content="dropped"),
                ],
                public_statement="A public",
            ),
            "B": _make_output(
                private_messages=[
                    PrivateMessage(recipient_id="A", content="reply"),
                ],
                public_statement="B public",
            ),
            "C": _make_output(public_statement="C public"),
            "D": _make_output(public_statement="D public", action_type="SILENT"),
        }
        authority_states = {aid: _make_authority(aid) for aid in ("A", "B", "C", "D")}

        # Original routing
        routed_orig = route_private_messages(outputs, graph)
        pool_orig = build_public_pool(outputs)
        feeds_orig = {
            aid: build_feed_input(aid, graph, pool_orig, routed_orig, authority_states)
            for aid in ("A", "B", "C", "D")
        }

        # Serialize and deserialize graph
        graph_data = graph.to_dict()
        graph_restored = RelationshipGraphV2.from_dict(graph_data)

        # Routing on restored graph
        routed_restored = route_private_messages(outputs, graph_restored)
        pool_restored = build_public_pool(outputs)
        feeds_restored = {
            aid: build_feed_input(
                aid, graph_restored, pool_restored, routed_restored, authority_states
            )
            for aid in ("A", "B", "C", "D")
        }

        # Results must be identical
        assert routed_orig == routed_restored
        assert pool_orig == pool_restored
        for aid in ("A", "B", "C", "D"):
            assert feeds_orig[aid].model_dump() == feeds_restored[aid].model_dump()

    def test_roundtrip_large_graph_deterministic(self):
        """Serialization is deterministic — two round-trips yield identical dict."""
        graph = _build_4agent_graph()

        dict1 = graph.to_dict()
        graph2 = RelationshipGraphV2.from_dict(dict1)
        dict2 = graph2.to_dict()

        assert dict1 == dict2


# ===========================================================================
# Scenario 5: Import from mirrorfish.engine works
# ===========================================================================


class TestPackageExports:
    """Verify that the package-level exports work correctly."""

    def test_import_relationship_graph_v2(self):
        """RelationshipGraphV2 importable from mirrorfish.engine."""
        from mirrorfish.engine import RelationshipGraphV2 as RGV2

        g = RGV2()
        g.add_node("x")
        assert "x" in g.nodes

    def test_import_routing_functions(self):
        """All routing functions importable from mirrorfish.engine."""
        from mirrorfish.engine import (
            FeedInput,
            build_feed_input,
            build_public_pool,
            route_private_messages,
        )

        # Basic smoke — functions are callable
        assert callable(route_private_messages)
        assert callable(build_public_pool)
        assert callable(build_feed_input)
        # FeedInput is a class
        fi = FeedInput(agent_id="test")
        assert fi.agent_id == "test"
        assert fi.public_items == []
        assert fi.private_messages == []
