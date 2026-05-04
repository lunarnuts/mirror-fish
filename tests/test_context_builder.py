"""Tests for context_builder and output_parser modules."""

from __future__ import annotations

import pytest

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.output_parser import (
    ParsedResponse,
    parse_agent_response,
    parse_batch_response,
)
from mirrorfish.models import AgentPersona, Opinion, WorkItem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def persona_registry() -> dict[str, AgentPersona]:
    """Registry with 3 key agents and 2 crowd agents."""
    return {
        "key_1": AgentPersona(
            id="key_1",
            name="Alice",
            role="economist",
            background="PhD in behavioral economics",
            traits=["analytical", "skeptical"],
            initial_opinion=Opinion(
                position="cautiously optimistic",
                confidence=0.7,
                reasoning="historical patterns suggest growth",
            ),
        ),
        "key_2": AgentPersona(
            id="key_2",
            name="Bob",
            role="journalist",
            background="Technology reporter for 10 years",
            traits=["curious", "contrarian"],
        ),
        "key_3": AgentPersona(
            id="key_3",
            name="Carol",
            role="engineer",
            background="Senior software engineer at a startup",
            traits=["pragmatic", "detail-oriented"],
        ),
        "crowd_1": AgentPersona(
            id="crowd_1",
            name="Crowd Member 1",
            role="general public",
            background="Office worker",
            traits=["moderate"],
        ),
        "crowd_2": AgentPersona(
            id="crowd_2",
            name="Crowd Member 2",
            role="general public",
            background="Student",
            traits=["enthusiastic"],
        ),
    }


@pytest.fixture
def key_agent_ids() -> list[str]:
    return ["key_1", "key_2", "key_3"]


@pytest.fixture
def all_agent_ids() -> list[str]:
    return ["key_1", "key_2", "key_3", "crowd_1", "crowd_2"]


@pytest.fixture
def world_state() -> str:
    return "The committee is debating whether to adopt a new AI policy framework."


@pytest.fixture
def context_builder(
    persona_registry: dict[str, AgentPersona],
    world_state: str,
    key_agent_ids: list[str],
    all_agent_ids: list[str],
) -> ContextBuilder:
    return ContextBuilder(
        persona_registry=persona_registry,
        world_state=world_state,
        key_agent_ids=key_agent_ids,
        all_agent_ids=all_agent_ids,
    )


# ===========================================================================
# Output Parser Tests
# ===========================================================================


class TestParseAgentResponse:
    """Tests for parse_agent_response (single-agent parsing)."""

    def test_full_response(self):
        """All sections present → fully populated ParsedResponse."""
        text = (
            "OPINION: We should proceed with caution\n"
            "CONFIDENCE: 0.8\n"
            "REASONING: The risks are manageable but real\n"
            "INFLUENCES: key_2, key_3\n"
            "SPEECH: I believe a measured approach is best"
        )
        result = parse_agent_response(text)

        assert isinstance(result, ParsedResponse)
        assert result.opinion.position == "We should proceed with caution"
        assert result.opinion.confidence == 0.8
        assert result.opinion.reasoning == "The risks are manageable but real"
        assert result.influences == ["key_2", "key_3"]
        assert result.speech == "I believe a measured approach is best"

    def test_missing_sections_use_defaults(self):
        """Missing sections fall back to defaults."""
        text = "OPINION: I agree\n"
        result = parse_agent_response(text)

        assert result.opinion.position == "I agree"
        assert result.opinion.confidence == 0.5  # default
        assert result.opinion.reasoning == "No reasoning provided"
        assert result.influences == []
        assert result.speech == ""

    def test_empty_text(self):
        """Empty text → all defaults."""
        result = parse_agent_response("")

        assert result.opinion.position == "No position stated"
        assert result.opinion.confidence == 0.5
        assert result.influences == []

    def test_confidence_percentage(self):
        """Percentage-style confidence (e.g. '80%') is normalized to 0-1."""
        text = "OPINION: Yes\nCONFIDENCE: 80%\n"
        result = parse_agent_response(text)
        assert result.opinion.confidence == 0.8

    def test_confidence_clamped(self):
        """Confidence out of range is clamped to [0, 1]."""
        text = "OPINION: Yes\nCONFIDENCE: 1.5\n"
        result = parse_agent_response(text)
        assert result.opinion.confidence == 1.0

    def test_influences_newline_separated(self):
        """Influences can be newline-separated."""
        text = (
            "OPINION: Agreed\n"
            "CONFIDENCE: 0.6\n"
            "REASONING: Because they said so\n"
            "INFLUENCES: key_1\nkey_2\nkey_3\n"
            "SPEECH: I concur"
        )
        result = parse_agent_response(text)
        assert "key_1" in result.influences
        assert "key_2" in result.influences

    def test_multiline_reasoning(self):
        """Reasoning that spans multiple lines is captured."""
        text = (
            "OPINION: Complex view\n"
            "CONFIDENCE: 0.9\n"
            "REASONING: First point here.\n"
            "Second point follows.\n"
            "Third consideration.\n"
            "SPEECH: Let me explain"
        )
        result = parse_agent_response(text)
        assert "First point here" in result.opinion.reasoning
        assert "Second point" in result.opinion.reasoning


class TestParseBatchResponse:
    """Tests for parse_batch_response (crowd batch parsing)."""

    def test_two_agents(self):
        """Batch with two agents → dict of two ParsedResponses."""
        text = (
            "AGENT:crowd_1\n"
            "OPINION: I support it\n"
            "CONFIDENCE: 0.6\n"
            "REASONING: Seems good\n"
            "INFLUENCES: key_1\n"
            "SPEECH: Sounds great\n"
            "AGENT:crowd_2\n"
            "OPINION: I'm unsure\n"
            "CONFIDENCE: 0.4\n"
            "REASONING: Need more info\n"
            "INFLUENCES: key_2\n"
            "SPEECH: I have doubts"
        )
        results = parse_batch_response(text)

        assert "crowd_1" in results
        assert "crowd_2" in results
        assert results["crowd_1"].opinion.position == "I support it"
        assert results["crowd_1"].opinion.confidence == 0.6
        assert results["crowd_2"].opinion.position == "I'm unsure"
        assert results["crowd_2"].opinion.confidence == 0.4

    def test_preamble_ignored(self):
        """Text before the first AGENT: delimiter is ignored."""
        text = (
            "Here are the responses:\n\n"
            "AGENT:crowd_1\n"
            "OPINION: Yes\n"
            "CONFIDENCE: 0.7\n"
            "REASONING: OK\n"
            "SPEECH: Sure\n"
        )
        results = parse_batch_response(text)
        assert "crowd_1" in results
        assert results["crowd_1"].opinion.position == "Yes"

    def test_no_delimiters_returns_empty(self):
        """Text without AGENT: delimiters → empty dict."""
        text = "OPINION: just an opinion\nCONFIDENCE: 0.5\n"
        results = parse_batch_response(text)
        assert results == {}

    def test_partial_sections_in_batch(self):
        """Agents with missing sections get defaults."""
        text = (
            "AGENT:crowd_1\n"
            "OPINION: I agree\n"
            "AGENT:crowd_2\n"
            "OPINION: Disagree\n"
            "CONFIDENCE: 0.9\n"
        )
        results = parse_batch_response(text)
        assert results["crowd_1"].opinion.confidence == 0.5  # default
        assert results["crowd_2"].opinion.confidence == 0.9


# ===========================================================================
# Context Builder Tests
# ===========================================================================


class TestContextBuilderKeyTask:
    """Tests for ContextBuilder building key agent tasks."""

    @pytest.mark.asyncio
    async def test_builds_key_task(self, context_builder: ContextBuilder):
        """Key agent gets individual persona-based task."""
        work_item = WorkItem(
            id="wi_1",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
            priority=2,
        )

        task = await context_builder.build_task(work_item)

        assert task.work_item == work_item
        # System prompt includes persona info
        assert "Alice" in task.system_prompt
        assert "economist" in task.system_prompt
        assert "analytical" in task.system_prompt
        # Context includes world state
        assert "AI policy framework" in task.context
        # Context includes round number
        assert "Round 1" in task.context
        # Context includes initial opinion
        assert "cautiously optimistic" in task.context

    @pytest.mark.asyncio
    async def test_key_task_has_interaction_targets(
        self, context_builder: ContextBuilder
    ):
        """Key agent context mentions interaction targets."""
        work_item = WorkItem(
            id="wi_2",
            agent_id="key_2",
            round_number=2,
            task_type="key",
            payload={},
        )

        task = await context_builder.build_task(work_item)

        # Should mention interacting with other agents
        assert "Interactions" in task.context

    @pytest.mark.asyncio
    async def test_key_task_with_memory(self, persona_registry, key_agent_ids, all_agent_ids, world_state):
        """Memory provider output is included in context."""

        async def mock_memory(agent_id: str, round_number: int) -> str:
            return f"Memory for {agent_id} round {round_number}: previously agreed"

        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state=world_state,
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            memory_provider=mock_memory,
        )

        work_item = WorkItem(
            id="wi_mem",
            agent_id="key_1",
            round_number=3,
            task_type="key",
            payload={},
        )

        task = await builder.build_task(work_item)
        assert "previously agreed" in task.context

    @pytest.mark.asyncio
    async def test_unknown_agent_gets_minimal_context(
        self, context_builder: ContextBuilder
    ):
        """Agent not in registry gets fallback persona."""
        work_item = WorkItem(
            id="wi_unknown",
            agent_id="key_3",  # exists in registry
            round_number=1,
            task_type="key",
            payload={},
        )
        # Remove from registry to simulate missing
        del context_builder._persona_registry["key_3"]

        task = await context_builder.build_task(work_item)
        # Should still produce a valid task
        assert task.system_prompt is not None
        assert task.context is not None


class TestContextBuilderCrowdTask:
    """Tests for ContextBuilder building crowd batch tasks."""

    @pytest.mark.asyncio
    async def test_builds_crowd_task(self, context_builder: ContextBuilder):
        """Crowd batch task has batch system prompt and observation context."""
        work_item = WorkItem(
            id="wi_crowd_1",
            agent_id="crowd_batch_1",
            round_number=1,
            task_type="crowd",
            payload={"agent_ids": ["crowd_1", "crowd_2"]},
        )

        task = await context_builder.build_task(work_item)

        assert task.work_item == work_item
        # System prompt mentions batch simulation
        assert "batch" in task.system_prompt.lower()
        # System prompt lists agent IDs
        assert "crowd_1" in task.system_prompt
        assert "crowd_2" in task.system_prompt
        # Context includes world state
        assert "AI policy framework" in task.context
        # Context mentions agent observations
        assert "observes" in task.context

    @pytest.mark.asyncio
    async def test_crowd_system_prompt_includes_format(
        self, context_builder: ContextBuilder
    ):
        """Crowd system prompt instructs on AGENT:{id} format."""
        work_item = WorkItem(
            id="wi_crowd_2",
            agent_id="crowd_batch_2",
            round_number=2,
            task_type="crowd",
            payload={"agent_ids": ["crowd_1"]},
        )

        task = await context_builder.build_task(work_item)
        assert "AGENT:" in task.system_prompt
        assert "OPINION:" in task.system_prompt

    @pytest.mark.asyncio
    async def test_empty_batch_produces_valid_task(
        self, context_builder: ContextBuilder
    ):
        """Empty agent_ids list still produces a valid task."""
        work_item = WorkItem(
            id="wi_empty",
            agent_id="crowd_batch_empty",
            round_number=1,
            task_type="crowd",
            payload={"agent_ids": []},
        )

        task = await context_builder.build_task(work_item)
        assert task.system_prompt is not None
        assert task.context is not None


class TestContextBuilderAsResolver:
    """Tests for ContextBuilder.as_task_resolver interface."""

    @pytest.mark.asyncio
    async def test_as_task_resolver_is_callable(
        self, context_builder: ContextBuilder
    ):
        """as_task_resolver returns a callable matching Worker's interface."""
        resolver = context_builder.as_task_resolver()
        assert callable(resolver)

        work_item = WorkItem(
            id="wi_resolver",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await resolver(work_item)
        assert task.work_item == work_item
        assert "Alice" in task.system_prompt


# ===========================================================================
# Quote Provider Integration Tests
# ===========================================================================


class TestContextBuilderQuoteProvider:
    """Tests for ContextBuilder cross-agent quote injection."""

    @pytest.mark.asyncio
    async def test_key_task_with_quote_provider(
        self, persona_registry, key_agent_ids, all_agent_ids, world_state
    ):
        """Mock quote_provider returns formatted quotes → context contains '## Arguments From Others'."""

        async def mock_quote_provider(
            agent_id: str, round_number: int, targets: list[str]
        ) -> str:
            return (
                "## Arguments From Others\n\n"
                '**Bob (journalist):** "I disagree strongly" (confidence: 0.9)\n\n'
                '**Carol (engineer):** "The data is unclear" (confidence: 0.4)'
            )

        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state=world_state,
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            quote_provider=mock_quote_provider,
        )

        work_item = WorkItem(
            id="wi_quotes_1",
            agent_id="key_1",
            round_number=3,
            task_type="key",
            payload={},
        )

        task = await builder.build_task(work_item)
        assert "## Arguments From Others" in task.context
        assert "I disagree strongly" in task.context
        assert "The data is unclear" in task.context

    @pytest.mark.asyncio
    async def test_key_task_quote_provider_empty(
        self, persona_registry, key_agent_ids, all_agent_ids, world_state
    ):
        """Mock returns '' → no arguments section in context."""

        async def mock_quote_provider(
            agent_id: str, round_number: int, targets: list[str]
        ) -> str:
            return ""

        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state=world_state,
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            quote_provider=mock_quote_provider,
        )

        work_item = WorkItem(
            id="wi_quotes_empty",
            agent_id="key_1",
            round_number=3,
            task_type="key",
            payload={},
        )

        task = await builder.build_task(work_item)
        assert "## Arguments From Others" not in task.context

    @pytest.mark.asyncio
    async def test_crowd_task_with_quote_provider(
        self, persona_registry, key_agent_ids, all_agent_ids, world_state
    ):
        """Mock quote_provider → crowd context contains quotes section."""

        async def mock_quote_provider(
            agent_id: str, round_number: int, targets: list[str]
        ) -> str:
            # Only return quotes if targets are key agents
            if any(t.startswith("key_") for t in targets):
                return (
                    "## Arguments From Others\n\n"
                    '**Alice (economist):** "The economy will grow" (confidence: 0.7)'
                )
            return ""

        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state=world_state,
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            quote_provider=mock_quote_provider,
        )

        work_item = WorkItem(
            id="wi_crowd_quotes",
            agent_id="crowd_batch_q",
            round_number=3,
            task_type="crowd",
            payload={"agent_ids": ["crowd_1", "crowd_2"]},
        )

        task = await builder.build_task(work_item)
        assert "## Arguments From Others" in task.context
        assert "The economy will grow" in task.context

    @pytest.mark.asyncio
    async def test_backward_compat_no_quote_provider(
        self, persona_registry, key_agent_ids, all_agent_ids, world_state
    ):
        """ContextBuilder without quote_provider still works (backward compat)."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state=world_state,
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
        )

        # Key task
        key_work = WorkItem(
            id="wi_compat_key",
            agent_id="key_1",
            round_number=2,
            task_type="key",
            payload={},
        )
        key_task = await builder.build_task(key_work)
        assert key_task.context is not None
        assert "## Arguments From Others" not in key_task.context

        # Crowd task
        crowd_work = WorkItem(
            id="wi_compat_crowd",
            agent_id="crowd_batch_compat",
            round_number=2,
            task_type="crowd",
            payload={"agent_ids": ["crowd_1"]},
        )
        crowd_task = await builder.build_task(crowd_work)
        assert crowd_task.context is not None
        assert "## Arguments From Others" not in crowd_task.context

    @pytest.mark.asyncio
    async def test_key_task_quotes_after_memory(
        self, persona_registry, key_agent_ids, all_agent_ids, world_state
    ):
        """Quotes appear after the memory section in key agent context."""

        async def mock_memory(agent_id: str, round_number: int) -> str:
            return "I remember agreeing last round."

        async def mock_quote_provider(
            agent_id: str, round_number: int, targets: list[str]
        ) -> str:
            return "## Arguments From Others\n\n**Bob:** disagrees"

        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state=world_state,
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            memory_provider=mock_memory,
            quote_provider=mock_quote_provider,
        )

        work_item = WorkItem(
            id="wi_order",
            agent_id="key_1",
            round_number=3,
            task_type="key",
            payload={},
        )

        task = await builder.build_task(work_item)
        memory_pos = task.context.index("Your Memory")
        quotes_pos = task.context.index("Arguments From Others")
        assert quotes_pos > memory_pos
