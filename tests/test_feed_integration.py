"""Integration tests proving belief isolation through the routing→feed pipeline.

These tests exercise the full trust boundary: graph → outputs → routing →
feed_agent → assertions. They prove that an agent's private beliefs NEVER
leak to other agents via the feed generation pipeline (R018 proof).

Uses an echo-style mock provider that returns all context it receives, making
any routing leakage detectable via simple string-in checks.
"""

from __future__ import annotations

import json

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.feed_agent import FeedAgent
from mirrorfish.engine.graph import RelationshipGraphV2
from mirrorfish.engine.routing import (
    FeedInput,
    build_feed_input,
    build_public_pool,
    route_private_messages,
)
from mirrorfish.models import AgentPersona, AgentTask, Opinion
from mirrorfish.models_v2 import (
    AgentAction,
    AgentFeed,
    AgentOutput,
    AuthorityState,
    CredibilityScore,
    FeedItem,
    GraphEdge,
    PrivateMessage,
)
from mirrorfish.providers.base import LLMProvider, LLMResponse


# ---------------------------------------------------------------------------
# Echo mock provider — returns all context it receives in JSON feed format
# ---------------------------------------------------------------------------


class _EchoFeedProvider(LLMProvider):
    """Mock provider that echoes all context content back as a valid JSON feed.

    This is critical for belief isolation testing: if routing accidentally
    passes beliefs to the feed agent, they will appear in the echoed output,
    and the test can detect them with simple string-in checks.
    """

    def __init__(self) -> None:
        self.calls: list[AgentTask] = []

    async def generate(self, task: AgentTask) -> LLMResponse:
        self.calls.append(task)
        # Echo the full context back inside a valid feed JSON structure
        context = task.context
        response = json.dumps({
            "items": [
                {
                    "source_agent_id": "echo",
                    "content": context,
                    "item_type": "post",
                    "round_number": 0,
                    "authority_weight": 1.0,
                }
            ],
            "summary": f"ECHO: {context[:200]}",
        })
        return LLMResponse(content=response, model="echo-model", input_tokens=10, output_tokens=50, latency_ms=1.0)

    async def count_tokens(self, text: str) -> int:
        return len(text.split())

    def model_name(self) -> str:
        return "echo-model"

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_config() -> SimulationConfig:
    return SimulationConfig(feed_attention_budget=10)


def _make_persona(agent_id: str) -> AgentPersona:
    return AgentPersona(
        id=agent_id,
        name=f"Agent {agent_id.upper()}",
        role="analyst",
        background="Domain expert",
        traits=["analytical", "independent"],
        initial_opinion=Opinion(position="neutral", confidence=0.5, reasoning="Default stance."),
    )


def _make_authority(agent_id: str, authority: float = 0.5) -> AuthorityState:
    return AuthorityState(
        agent_id=agent_id,
        credibility=CredibilityScore(
            base_authority=authority,
            dynamic_credibility=authority,
            effective_authority=authority,
        ),
    )


# ---------------------------------------------------------------------------
# Test 1: Belief isolation proof (R018 critical)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_belief_isolation_full_pipeline():
    """Agent A's unique belief NEVER appears in Agent B/C's feed.

    This is the critical R018 proof. Three agents have unique marker beliefs.
    The full pipeline (build_public_pool → route_private_messages →
    build_feed_input → FeedAgent.generate_feed) is run. The echo provider
    returns everything it receives. We assert each agent's belief marker
    is ABSENT from every other agent's feed content.
    """
    # Unique marker strings that are trivially searchable
    beliefs = {
        "alpha": "SECRET_BELIEF_ALPHA_7x9k2",
        "beta": "SECRET_BELIEF_BETA_3m5q8",
        "gamma": "SECRET_BELIEF_GAMMA_1p4w6",
    }

    # Agent outputs — each has a unique belief but generic public statements
    outputs: dict[str, AgentOutput] = {
        "alpha": AgentOutput(
            belief=beliefs["alpha"],
            public_statement="I think the market is bearish.",
            private_messages=[],
            confidence=0.8,
            reasoning="Based on my analysis of trends.",
            action=AgentAction(type="POST"),
        ),
        "beta": AgentOutput(
            belief=beliefs["beta"],
            public_statement="Technology adoption continues to grow.",
            private_messages=[],
            confidence=0.7,
            reasoning="Empirical data shows acceleration.",
            action=AgentAction(type="POST"),
        ),
        "gamma": AgentOutput(
            belief=beliefs["gamma"],
            public_statement="Regulatory changes are coming.",
            private_messages=[],
            confidence=0.6,
            reasoning="Political signals are clear.",
            action=AgentAction(type="POST"),
        ),
    }

    # Build graph — no alliances (isolated agents)
    graph = RelationshipGraphV2()
    for agent_id in outputs:
        graph.add_node(agent_id)

    # Run full routing pipeline
    public_pool = build_public_pool(outputs)
    routed_privates = route_private_messages(outputs, graph)
    authority_states = {aid: _make_authority(aid) for aid in outputs}

    # Generate feeds via FeedAgent with echo provider
    config = _make_config()
    provider = _EchoFeedProvider()
    feed_agent = FeedAgent(provider=provider, config=config)

    for agent_id in outputs:
        feed_input = build_feed_input(
            agent_id=agent_id,
            graph=graph,
            public_pool=public_pool,
            routed_privates=routed_privates,
            authority_states=authority_states,
        )
        persona = _make_persona(agent_id)
        feed = await feed_agent.generate_feed(feed_input, persona, config)

        # CRITICAL ASSERTION: This agent's feed must NOT contain any OTHER
        # agent's belief. Its own belief is also never passed through routing.
        for other_id, other_belief in beliefs.items():
            feed_text = " ".join(item.content for item in feed.items)
            feed_text += " " + feed.summary
            assert other_belief not in feed_text, (
                f"Belief isolation VIOLATED: {other_id}'s belief "
                f"'{other_belief}' found in {agent_id}'s feed"
            )

    # Also verify the provider never received any belief in its context
    for call in provider.calls:
        for belief_owner, belief_text in beliefs.items():
            assert belief_text not in call.context, (
                f"Routing leaked {belief_owner}'s belief to feed agent context"
            )


# ---------------------------------------------------------------------------
# Test 2: Allied private message visibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_allied_private_message_visibility():
    """Allied agent B sees A's private message; non-ally C does not.

    A sends private message to B (ally). The routing layer delivers it to B.
    B's feed includes the private message content. C (non-ally) never sees it.
    """
    private_content = "PRIVATE_MSG_MARKER_8j2n4"

    outputs: dict[str, AgentOutput] = {
        "alice": AgentOutput(
            belief="Alice's private belief",
            public_statement="Alice speaks publicly.",
            private_messages=[
                PrivateMessage(recipient_id="bob", content=private_content),
            ],
            confidence=0.8,
            reasoning="Reasoning private.",
            action=AgentAction(type="POST"),
        ),
        "bob": AgentOutput(
            belief="Bob's private belief",
            public_statement="Bob speaks publicly.",
            private_messages=[],
            confidence=0.7,
            reasoning="Reasoning private.",
            action=AgentAction(type="POST"),
        ),
        "charlie": AgentOutput(
            belief="Charlie's private belief",
            public_statement="Charlie speaks publicly.",
            private_messages=[],
            confidence=0.6,
            reasoning="Reasoning private.",
            action=AgentAction(type="POST"),
        ),
    }

    # Build graph: alice → bob alliance, charlie isolated
    graph = RelationshipGraphV2()
    for agent_id in outputs:
        graph.add_node(agent_id)
    graph.add_edge(GraphEdge(
        source_id="alice", target_id="bob", edge_type="enables"
    ))

    # Run routing
    public_pool = build_public_pool(outputs)
    routed_privates = route_private_messages(outputs, graph)
    authority_states = {aid: _make_authority(aid) for aid in outputs}
    config = _make_config()
    provider = _EchoFeedProvider()
    feed_agent = FeedAgent(provider=provider, config=config)

    # Bob's feed SHOULD contain the private message
    bob_feed_input = build_feed_input(
        agent_id="bob",
        graph=graph,
        public_pool=public_pool,
        routed_privates=routed_privates,
        authority_states=authority_states,
    )
    bob_feed = await feed_agent.generate_feed(
        bob_feed_input, _make_persona("bob"), config
    )
    bob_feed_text = " ".join(item.content for item in bob_feed.items)
    bob_feed_text += " " + bob_feed.summary
    assert private_content in bob_feed_text, (
        f"Bob (ally) should see private message '{private_content}'"
    )

    # Charlie's feed must NOT contain the private message
    charlie_feed_input = build_feed_input(
        agent_id="charlie",
        graph=graph,
        public_pool=public_pool,
        routed_privates=routed_privates,
        authority_states=authority_states,
    )
    charlie_feed = await feed_agent.generate_feed(
        charlie_feed_input, _make_persona("charlie"), config
    )
    charlie_feed_text = " ".join(item.content for item in charlie_feed.items)
    charlie_feed_text += " " + charlie_feed.summary
    assert private_content not in charlie_feed_text, (
        f"Charlie (non-ally) must NOT see private message '{private_content}'"
    )


# ---------------------------------------------------------------------------
# Test 3: SILENT agent exclusion from crowd feed
# ---------------------------------------------------------------------------


def test_silent_agent_excluded_from_crowd_feed():
    """Agent with SILENT action does not appear in crowd feed output."""
    outputs: dict[str, AgentOutput] = {
        "visible": AgentOutput(
            belief="Visible's belief",
            public_statement="I am visible.",
            private_messages=[],
            confidence=0.8,
            reasoning="Reasoning.",
            action=AgentAction(type="POST"),
        ),
        "silent_one": AgentOutput(
            belief="Silent's belief",
            public_statement="I should not be seen.",
            private_messages=[],
            confidence=0.5,
            reasoning="Reasoning.",
            action=AgentAction(type="SILENT"),
        ),
        "also_visible": AgentOutput(
            belief="Also visible's belief",
            public_statement="I am also visible.",
            private_messages=[],
            confidence=0.6,
            reasoning="Reasoning.",
            action=AgentAction(type="POST"),
        ),
    }

    public_pool = build_public_pool(outputs)
    authority_states = {
        "visible": _make_authority("visible", 0.9),
        "silent_one": _make_authority("silent_one", 0.8),
        "also_visible": _make_authority("also_visible", 0.7),
    }
    config = _make_config()
    provider = _EchoFeedProvider()
    feed_agent = FeedAgent(provider=provider, config=config)

    crowd_feed = feed_agent.generate_crowd_feed(public_pool, authority_states, config)

    # SILENT agent must not appear
    assert "silent_one" not in crowd_feed
    assert "I should not be seen" not in crowd_feed

    # Visible agents should appear
    assert "visible" in crowd_feed
    assert "I am visible." in crowd_feed
    assert "also_visible" in crowd_feed
    assert "I am also visible." in crowd_feed


# ---------------------------------------------------------------------------
# Test 4: Crowd feed authority ordering
# ---------------------------------------------------------------------------


def test_crowd_feed_authority_ordering():
    """Crowd feed output is ordered by authority descending."""
    outputs: dict[str, AgentOutput] = {
        "low": AgentOutput(
            belief="Low authority belief",
            public_statement="Low statement.",
            private_messages=[],
            confidence=0.5,
            reasoning="R.",
            action=AgentAction(type="POST"),
        ),
        "high": AgentOutput(
            belief="High authority belief",
            public_statement="High statement.",
            private_messages=[],
            confidence=0.9,
            reasoning="R.",
            action=AgentAction(type="POST"),
        ),
        "mid": AgentOutput(
            belief="Mid authority belief",
            public_statement="Mid statement.",
            private_messages=[],
            confidence=0.7,
            reasoning="R.",
            action=AgentAction(type="POST"),
        ),
    }

    public_pool = build_public_pool(outputs)
    authority_states = {
        "low": _make_authority("low", 0.2),
        "high": _make_authority("high", 0.9),
        "mid": _make_authority("mid", 0.5),
    }
    config = _make_config()
    provider = _EchoFeedProvider()
    feed_agent = FeedAgent(provider=provider, config=config)

    crowd_feed = feed_agent.generate_crowd_feed(public_pool, authority_states, config)
    lines = crowd_feed.strip().split("\n")

    # Verify ordering: high (0.9), mid (0.5), low (0.2)
    assert len(lines) == 3
    assert lines[0].startswith("[high")
    assert lines[1].startswith("[mid")
    assert lines[2].startswith("[low")


# ---------------------------------------------------------------------------
# Test 5: Engine export
# ---------------------------------------------------------------------------


def test_engine_exports_feed_agent():
    """FeedAgent is importable from mirrorfish.engine."""
    from mirrorfish.engine import FeedAgent as ExportedFeedAgent

    assert ExportedFeedAgent is FeedAgent


# ---------------------------------------------------------------------------
# Test 6: Belief isolation with reasoning field (extra paranoia)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reasoning_never_leaks_to_other_agents():
    """Agent reasoning fields never appear in other agents' feeds.

    Reasoning is internal rationale and must be strictly isolated, same as
    beliefs. This test adds a paranoia layer beyond test_belief_isolation.
    """
    reasoning_markers = {
        "alpha": "REASONING_MARKER_ALPHA_5t7r2",
        "beta": "REASONING_MARKER_BETA_9q1m6",
    }

    outputs: dict[str, AgentOutput] = {
        "alpha": AgentOutput(
            belief="Alpha general belief",
            public_statement="Alpha public statement.",
            private_messages=[],
            confidence=0.8,
            reasoning=reasoning_markers["alpha"],
            action=AgentAction(type="POST"),
        ),
        "beta": AgentOutput(
            belief="Beta general belief",
            public_statement="Beta public statement.",
            private_messages=[],
            confidence=0.7,
            reasoning=reasoning_markers["beta"],
            action=AgentAction(type="POST"),
        ),
    }

    graph = RelationshipGraphV2()
    for agent_id in outputs:
        graph.add_node(agent_id)

    public_pool = build_public_pool(outputs)
    routed_privates = route_private_messages(outputs, graph)
    authority_states = {aid: _make_authority(aid) for aid in outputs}
    config = _make_config()
    provider = _EchoFeedProvider()
    feed_agent = FeedAgent(provider=provider, config=config)

    for agent_id in outputs:
        feed_input = build_feed_input(
            agent_id=agent_id,
            graph=graph,
            public_pool=public_pool,
            routed_privates=routed_privates,
            authority_states=authority_states,
        )
        persona = _make_persona(agent_id)
        feed = await feed_agent.generate_feed(feed_input, persona, config)

        # No agent's reasoning should appear in any feed
        for other_id, marker in reasoning_markers.items():
            feed_text = " ".join(item.content for item in feed.items)
            feed_text += " " + feed.summary
            assert marker not in feed_text, (
                f"Reasoning leak: {other_id}'s reasoning found in {agent_id}'s feed"
            )

    # Verify provider never received reasoning
    for call in provider.calls:
        for owner, marker in reasoning_markers.items():
            assert marker not in call.context, (
                f"Routing leaked {owner}'s reasoning to feed agent context"
            )
