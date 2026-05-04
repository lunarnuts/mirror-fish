"""Unit tests for FeedAgent — LLM-based and rule-based feed generation.

Uses a test-local _MockFeedProvider (subclass of LLMProvider) to avoid
modifying the existing MockProvider (R017 backward compatibility).
"""

from __future__ import annotations

import json

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.feed_agent import FeedAgent
from mirrorfish.engine.routing import FeedInput
from mirrorfish.models import AgentPersona, AgentTask, Opinion
from mirrorfish.models_v2 import AgentFeed, AuthorityState, CredibilityScore, FeedItem
from mirrorfish.providers.base import LLMProvider, LLMResponse, ProviderError


# ---------------------------------------------------------------------------
# Test-local mock provider
# ---------------------------------------------------------------------------


class _MockFeedProvider(LLMProvider):
    """Test-local provider with configurable responses.

    Accepts a response string (or an exception to raise) at construction.
    Records calls for assertion.
    """

    def __init__(
        self,
        response_content: str = "",
        *,
        raise_on_generate: Exception | None = None,
    ) -> None:
        self._response_content = response_content
        self._raise_on_generate = raise_on_generate
        self.calls: list[AgentTask] = []

    async def generate(self, task: AgentTask) -> LLMResponse:
        self.calls.append(task)
        if self._raise_on_generate is not None:
            raise self._raise_on_generate
        return LLMResponse(
            content=self._response_content,
            model="test-model",
            input_tokens=10,
            output_tokens=5,
            latency_ms=1.0,
        )

    async def count_tokens(self, text: str) -> int:
        return len(text.split())

    def model_name(self) -> str:
        return "test-model"

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> SimulationConfig:
    defaults = {"provider": "mock", "feed_attention_budget": 5}
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def _make_persona(agent_id: str = "agent_alpha") -> AgentPersona:
    return AgentPersona(
        id=agent_id,
        name="Alpha",
        role="analyst",
        background="Senior policy analyst",
        traits=["analytical", "cautious"],
        initial_opinion=Opinion(
            position="neutral", confidence=0.5, reasoning="No data yet"
        ),
    )


def _make_feed_input(
    agent_id: str = "agent_alpha",
    public_items: list[dict] | None = None,
    authority_context: dict[str, float] | None = None,
) -> FeedInput:
    if public_items is None:
        public_items = [
            {"source_agent_id": "agent_beta", "content": "Statement from Beta"},
            {"source_agent_id": "agent_gamma", "content": "Statement from Gamma"},
        ]
    if authority_context is None:
        authority_context = {"agent_beta": 0.8, "agent_gamma": 0.6}
    return FeedInput(
        agent_id=agent_id,
        public_items=public_items,
        authority_context=authority_context,
    )


def _make_authority_state(agent_id: str, authority: float) -> AuthorityState:
    return AuthorityState(
        agent_id=agent_id,
        credibility=CredibilityScore(
            base_authority=authority,
            dynamic_credibility=0.0,
            effective_authority=authority,
        ),
    )


def _valid_llm_json(items: list[dict] | None = None, summary: str = "Curated summary") -> str:
    """Build a valid JSON response mimicking LLM output."""
    if items is None:
        items = [
            {
                "source_agent_id": "agent_beta",
                "content": "Beta says something interesting",
                "item_type": "post",
                "round_number": 1,
                "authority_weight": 0.8,
            },
            {
                "source_agent_id": "agent_gamma",
                "content": "Gamma contributes a reframe",
                "item_type": "reframe",
                "round_number": 1,
                "authority_weight": 0.6,
            },
        ]
    return json.dumps({"items": items, "summary": summary})


# ---------------------------------------------------------------------------
# Tests: generate_feed() happy path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_feed_happy_path():
    """Valid JSON from LLM → correct AgentFeed returned."""
    provider = _MockFeedProvider(response_content=_valid_llm_json())
    config = _make_config()
    agent = FeedAgent(provider, config)

    feed_input = _make_feed_input()
    persona = _make_persona()

    result = await agent.generate_feed(feed_input, persona, config)

    assert isinstance(result, AgentFeed)
    assert result.agent_id == "agent_alpha"
    assert len(result.items) == 2
    assert result.items[0].source_agent_id == "agent_beta"
    assert result.items[0].content == "Beta says something interesting"
    assert result.items[0].item_type == "post"
    assert result.items[1].source_agent_id == "agent_gamma"
    assert result.items[1].item_type == "reframe"
    assert result.summary == "Curated summary"


@pytest.mark.asyncio
async def test_generate_feed_markdown_fenced_json():
    """LLM wraps JSON in markdown code fences → still parses correctly."""
    fenced = "```json\n" + _valid_llm_json() + "\n```"
    provider = _MockFeedProvider(response_content=fenced)
    config = _make_config()
    agent = FeedAgent(provider, config)

    result = await agent.generate_feed(_make_feed_input(), _make_persona(), config)

    assert isinstance(result, AgentFeed)
    assert len(result.items) == 2
    assert result.summary == "Curated summary"


# ---------------------------------------------------------------------------
# Tests: generate_feed() error/fallback paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_feed_provider_error_fallback():
    """ProviderError → fallback AgentFeed with raw public items."""
    provider = _MockFeedProvider(raise_on_generate=ProviderError("API down"))
    config = _make_config()
    agent = FeedAgent(provider, config)

    feed_input = _make_feed_input()
    result = await agent.generate_feed(feed_input, _make_persona(), config)

    assert isinstance(result, AgentFeed)
    assert result.agent_id == "agent_alpha"
    assert "Fallback" in result.summary
    # Fallback should contain one item per public_item
    assert len(result.items) == 2
    assert result.items[0].source_agent_id == "agent_beta"
    assert result.items[0].authority_weight == 0.8


@pytest.mark.asyncio
async def test_generate_feed_unparseable_json_fallback():
    """Non-JSON response → fallback AgentFeed, no exception."""
    provider = _MockFeedProvider(response_content="This is not JSON at all!")
    config = _make_config()
    agent = FeedAgent(provider, config)

    result = await agent.generate_feed(_make_feed_input(), _make_persona(), config)

    assert isinstance(result, AgentFeed)
    assert "Fallback" in result.summary
    assert len(result.items) == 2


@pytest.mark.asyncio
async def test_generate_feed_missing_fields_fallback():
    """JSON missing required 'source_agent_id' in item → fallback."""
    # items[0] has no source_agent_id key → KeyError during validation
    bad_json = json.dumps({
        "items": [{"content": "no source id"}],
        "summary": "bad",
    })
    provider = _MockFeedProvider(response_content=bad_json)
    config = _make_config()
    agent = FeedAgent(provider, config)

    result = await agent.generate_feed(_make_feed_input(), _make_persona(), config)

    # Should fallback because of KeyError on item_data["source_agent_id"]
    assert isinstance(result, AgentFeed)
    assert "Fallback" in result.summary


@pytest.mark.asyncio
async def test_generate_feed_unexpected_exception_fallback():
    """Arbitrary exception → fallback AgentFeed via catch-all handler."""
    provider = _MockFeedProvider(raise_on_generate=RuntimeError("something weird"))
    config = _make_config()
    agent = FeedAgent(provider, config)

    result = await agent.generate_feed(_make_feed_input(), _make_persona(), config)

    assert isinstance(result, AgentFeed)
    assert "Fallback" in result.summary


@pytest.mark.asyncio
async def test_generate_feed_items_not_trimmed_by_code():
    """LLM returns more items than feed_attention_budget — code passes them through.

    The attention_budget is communicated to the LLM via prompt context, but
    generate_feed() does NOT enforce trimming in code. This test documents
    the current boundary: items from LLM are trusted as-is.
    """
    many_items = [
        {
            "source_agent_id": f"agent_{i}",
            "content": f"Statement {i}",
            "item_type": "post",
            "round_number": 1,
            "authority_weight": 0.5,
        }
        for i in range(10)
    ]
    provider = _MockFeedProvider(response_content=json.dumps({
        "items": many_items,
        "summary": "Lots of items",
    }))
    config = _make_config(feed_attention_budget=3)
    agent = FeedAgent(provider, config)

    result = await agent.generate_feed(_make_feed_input(), _make_persona(), config)

    # All 10 items come through — no code-level trimming
    assert len(result.items) == 10


# ---------------------------------------------------------------------------
# Tests: generate_crowd_feed()
# ---------------------------------------------------------------------------


def test_crowd_feed_sorted_by_authority_descending():
    """Items sorted by authority weight descending in output."""
    provider = _MockFeedProvider()
    config = _make_config(feed_attention_budget=10)
    agent = FeedAgent(provider, config)

    public_pool = {
        "agent_low": "I have low authority",
        "agent_high": "I have high authority",
        "agent_mid": "I have mid authority",
    }
    authority_states = {
        "agent_low": _make_authority_state("agent_low", 0.2),
        "agent_high": _make_authority_state("agent_high", 0.9),
        "agent_mid": _make_authority_state("agent_mid", 0.5),
    }

    result = agent.generate_crowd_feed(public_pool, authority_states, config)
    lines = result.strip().split("\n")

    assert len(lines) == 3
    # Highest authority first
    assert "agent_high" in lines[0]
    assert "agent_mid" in lines[1]
    assert "agent_low" in lines[2]


def test_crowd_feed_respects_attention_budget():
    """Only top N items returned where N = config.feed_attention_budget."""
    provider = _MockFeedProvider()
    config = _make_config(feed_attention_budget=2)
    agent = FeedAgent(provider, config)

    public_pool = {
        "agent_a": "Statement A",
        "agent_b": "Statement B",
        "agent_c": "Statement C",
        "agent_d": "Statement D",
    }
    authority_states = {
        "agent_a": _make_authority_state("agent_a", 0.9),
        "agent_b": _make_authority_state("agent_b", 0.8),
        "agent_c": _make_authority_state("agent_c", 0.3),
        "agent_d": _make_authority_state("agent_d", 0.1),
    }

    result = agent.generate_crowd_feed(public_pool, authority_states, config)
    lines = result.strip().split("\n")

    assert len(lines) == 2
    assert "agent_a" in lines[0]
    assert "agent_b" in lines[1]


def test_crowd_feed_empty_pool():
    """Empty public pool → empty string."""
    provider = _MockFeedProvider()
    config = _make_config()
    agent = FeedAgent(provider, config)

    result = agent.generate_crowd_feed({}, {}, config)
    assert result == ""


def test_crowd_feed_single_item():
    """Single item pool → returns that item formatted correctly."""
    provider = _MockFeedProvider()
    config = _make_config(feed_attention_budget=5)
    agent = FeedAgent(provider, config)

    public_pool = {"agent_solo": "My only statement"}
    authority_states = {
        "agent_solo": _make_authority_state("agent_solo", 0.7),
    }

    result = agent.generate_crowd_feed(public_pool, authority_states, config)

    assert result == "[agent_solo (authority: 0.7)]: My only statement"


def test_crowd_feed_format_check():
    """Each line matches expected format: [Agent X (authority: Y.Y)]: statement."""
    provider = _MockFeedProvider()
    config = _make_config(feed_attention_budget=3)
    agent = FeedAgent(provider, config)

    public_pool = {
        "agent_x": "X statement",
        "agent_y": "Y statement",
    }
    authority_states = {
        "agent_x": _make_authority_state("agent_x", 0.85),
        "agent_y": _make_authority_state("agent_y", 0.42),
    }

    result = agent.generate_crowd_feed(public_pool, authority_states, config)
    lines = result.strip().split("\n")

    for line in lines:
        # Check format: [agent_id (authority: X.X)]: content
        assert line.startswith("[")
        assert "(authority: " in line
        assert ")]: " in line

    # Verify exact formatting with .1f precision
    assert "[agent_x (authority: 0.8)]: X statement" in lines[0]
    assert "[agent_y (authority: 0.4)]: Y statement" in lines[1]


def test_crowd_feed_default_authority_for_unknown_agents():
    """Agents not in authority_states get default authority of 0.5."""
    provider = _MockFeedProvider()
    config = _make_config(feed_attention_budget=5)
    agent = FeedAgent(provider, config)

    public_pool = {"agent_unknown": "I have no authority state"}
    authority_states: dict[str, AuthorityState] = {}

    result = agent.generate_crowd_feed(public_pool, authority_states, config)

    assert "[agent_unknown (authority: 0.5)]: I have no authority state" == result
