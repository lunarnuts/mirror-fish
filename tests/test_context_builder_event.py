"""Tests for ContextBuilder.inject_event() — event injection into world state."""

import pytest

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.models import AgentPersona, WorkItem


@pytest.fixture
def persona_registry() -> dict[str, AgentPersona]:
    """Minimal persona registry for testing."""
    persona = AgentPersona(
        id="agent-1",
        name="Test Agent",
        role="analyst",
        background="Tech industry analyst",
        traits=["curious"],
    )
    return {persona.id: persona}


@pytest.fixture
def builder(persona_registry: dict[str, AgentPersona]) -> ContextBuilder:
    """ContextBuilder instance with a simple world state."""
    return ContextBuilder(
        persona_registry=persona_registry,
        world_state="The AI industry is evolving rapidly.",
        key_agent_ids=["agent-1"],
        all_agent_ids=["agent-1"],
    )


class TestInjectEvent:
    """Tests for ContextBuilder.inject_event()."""

    def test_appends_breaking_event_section(self, builder: ContextBuilder) -> None:
        """inject_event appends a '## Breaking Event' section to world state."""
        builder.inject_event("Major AI platform goes offline for 6 hours")
        # Access private attribute to verify mutation
        assert "## Breaking Event" in builder._world_state
        assert "Major AI platform goes offline for 6 hours" in builder._world_state

    def test_preserves_original_world_state(self, builder: ContextBuilder) -> None:
        """Original world state is preserved after injection."""
        builder.inject_event("Breaking news event")
        assert builder._world_state.startswith("The AI industry is evolving rapidly.")

    def test_multiple_events_appended_sequentially(
        self, builder: ContextBuilder
    ) -> None:
        """Multiple inject_event calls append multiple sections."""
        builder.inject_event("First disruption")
        builder.inject_event("Second disruption")
        assert builder._world_state.count("## Breaking Event") == 2
        assert "First disruption" in builder._world_state
        assert "Second disruption" in builder._world_state

    @pytest.mark.asyncio
    async def test_event_appears_in_agent_task_context(
        self, builder: ContextBuilder
    ) -> None:
        """Injected event appears in the context of a built AgentTask."""
        builder.inject_event("AI coding platform reports 40% error rate")

        work_item = WorkItem(
            id="wi-1",
            agent_id="agent-1",
            round_number=2,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)

        assert "## Breaking Event" in task.context
        assert "AI coding platform reports 40% error rate" in task.context

    @pytest.mark.asyncio
    async def test_event_appears_in_crowd_task_context(
        self, persona_registry: dict[str, AgentPersona]
    ) -> None:
        """Injected event also appears in crowd batch contexts."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Tech landscape is changing.",
            key_agent_ids=["agent-1"],
            all_agent_ids=["agent-1"],
        )
        builder.inject_event("Major outage across cloud providers")

        work_item = WorkItem(
            id="wi-crowd-1",
            agent_id="crowd-batch",
            round_number=3,
            task_type="crowd",
            payload={"agent_ids": ["agent-1"]},
        )
        task = await builder.build_task(work_item)

        assert "## Breaking Event" in task.context
        assert "Major outage across cloud providers" in task.context
