"""Integration tests for cross-agent quote injection end-to-end.

Proves the full read path: write round 1 opinions → build context for round 2
→ context contains cross-agent quotes with correct agent names.

Uses real MemoryStore (file-based) to exercise the full read path.
"""

from __future__ import annotations

import pytest

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.memory import MemoryStore, SlidingWindow, create_memory_provider
from mirrorfish.memory.provider import create_quote_provider
from mirrorfish.memory.schemas import RoundMemory
from mirrorfish.models import AgentPersona, Opinion, WorkItem


@pytest.fixture
def persona_registry() -> dict[str, AgentPersona]:
    """Three key agents with distinct named personas."""
    return {
        "key_1": AgentPersona(
            id="key_1",
            name="Alice",
            role="economist",
            background="macroeconomics professor",
            traits=["analytical", "data-driven"],
        ),
        "key_2": AgentPersona(
            id="key_2",
            name="Bob",
            role="engineer",
            background="senior systems engineer",
            traits=["pragmatic", "risk-averse"],
        ),
        "key_3": AgentPersona(
            id="key_3",
            name="Carol",
            role="ethicist",
            background="applied ethics researcher",
            traits=["principled", "nuanced"],
        ),
    }


def _write_opinion(
    store: MemoryStore,
    agent_id: str,
    round_number: int,
    position: str,
    confidence: float,
    reasoning: str = "This is my reasoning on the topic.",
) -> None:
    """Helper: write a round memory with a specific opinion."""
    store.write_round(
        RoundMemory(
            agent_id=agent_id,
            round_number=round_number,
            opinion=Opinion(
                position=position,
                confidence=confidence,
                reasoning=reasoning,
            ),
        )
    )


# ------------------------------------------------------------------
# Test: Full end-to-end — round 1 opinions → round 2 quotes in context
# ------------------------------------------------------------------


class TestCrossAgentIntegration:
    """Integration tests proving the full quote injection pipeline."""

    @pytest.mark.asyncio
    async def test_round2_context_contains_opposing_quotes(
        self, tmp_path, persona_registry
    ):
        """Write round 1 opinions, build round 2 context → quotes appear."""
        store = MemoryStore(str(tmp_path))

        # Write round 1 opinions with divergent confidences
        _write_opinion(store, "key_1", 1, "AI will be beneficial", 0.9,
                       "Strong evidence from historical tech adoption patterns")
        _write_opinion(store, "key_2", 1, "AI poses significant risks", 0.3,
                       "Safety alignment is unsolved and deployment is premature")
        _write_opinion(store, "key_3", 1, "AI impact depends on governance", 0.6,
                       "Institutions matter more than the technology itself")

        # Set up providers with real MemoryStore
        memory_window = SlidingWindow(window_size=5, token_budget=2000)
        memory_provider = create_memory_provider(store, memory_window)
        quote_provider = create_quote_provider(store, persona_registry)

        # Create ContextBuilder
        all_ids = list(persona_registry.keys())
        context_builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debate on AI's societal impact",
            key_agent_ids=all_ids,
            all_agent_ids=all_ids,
            memory_provider=memory_provider,
            quote_provider=quote_provider,
        )

        # Build task for key_1 at round 2
        work_item = WorkItem(
            id="wi_integration_1",
            agent_id="key_1",
            round_number=2,
            task_type="key",
            payload={},
            priority=2,
        )
        task = await context_builder.build_task(work_item)

        # Assert quotes section is present in context
        assert "## Arguments From Others" in task.context

        # Assert at least one other agent's name appears (Bob or Carol)
        has_agent_name = "Bob" in task.context or "Carol" in task.context
        assert has_agent_name, (
            f"Expected another agent's name in context, got:\n{task.context}"
        )

        # Assert confidence attribution is present
        assert "confidence:" in task.context.lower() or "confidence" in task.context.lower()

    @pytest.mark.asyncio
    async def test_round1_produces_no_quotes_section(
        self, tmp_path, persona_registry
    ):
        """Round 1 has no prior data — quotes section should be absent."""
        store = MemoryStore(str(tmp_path))

        quote_provider = create_quote_provider(store, persona_registry)
        memory_window = SlidingWindow(window_size=5, token_budget=2000)
        memory_provider = create_memory_provider(store, memory_window)

        all_ids = list(persona_registry.keys())
        context_builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debate on AI's societal impact",
            key_agent_ids=all_ids,
            all_agent_ids=all_ids,
            memory_provider=memory_provider,
            quote_provider=quote_provider,
        )

        work_item = WorkItem(
            id="wi_round1",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
            priority=2,
        )
        task = await context_builder.build_task(work_item)

        # No quotes section on round 1 — silence is correct behavior
        assert "## Arguments From Others" not in task.context

    @pytest.mark.asyncio
    async def test_no_quotes_when_targets_have_no_prior_data(
        self, tmp_path, persona_registry
    ):
        """Round 2 but targets have no round 1 data → quotes section absent."""
        store = MemoryStore(str(tmp_path))

        # Only key_1 has round 1 data — targets (key_2, key_3) do NOT
        _write_opinion(store, "key_1", 1, "AI will be beneficial", 0.9,
                       "Strong evidence supports this")

        quote_provider = create_quote_provider(store, persona_registry)
        memory_window = SlidingWindow(window_size=5, token_budget=2000)
        memory_provider = create_memory_provider(store, memory_window)

        all_ids = list(persona_registry.keys())
        context_builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debate on AI's societal impact",
            key_agent_ids=all_ids,
            all_agent_ids=all_ids,
            memory_provider=memory_provider,
            quote_provider=quote_provider,
        )

        work_item = WorkItem(
            id="wi_no_targets",
            agent_id="key_1",
            round_number=2,
            task_type="key",
            payload={},
            priority=2,
        )
        task = await context_builder.build_task(work_item)

        # Targets have no prior data → no quotes
        assert "## Arguments From Others" not in task.context

    @pytest.mark.asyncio
    async def test_crowd_agent_also_receives_quotes(
        self, tmp_path, persona_registry
    ):
        """Crowd agent at round 2 receives quotes from key agents."""
        store = MemoryStore(str(tmp_path))

        # Write round 1 opinions for key agents
        _write_opinion(store, "key_1", 1, "AI will be beneficial", 0.9,
                       "Tech historically improves welfare")
        _write_opinion(store, "key_2", 1, "AI is dangerous", 0.3,
                       "Alignment risk is unacceptable")
        _write_opinion(store, "key_3", 1, "Governance is key", 0.6,
                       "Policy determines outcomes")

        quote_provider = create_quote_provider(store, persona_registry)
        memory_window = SlidingWindow(window_size=5, token_budget=2000)
        memory_provider = create_memory_provider(store, memory_window)

        # Add a crowd agent to the registry
        extended_registry = {**persona_registry}
        extended_registry["crowd_1"] = AgentPersona(
            id="crowd_1",
            name="Dave",
            role="citizen",
            background="engaged citizen",
            traits=["curious"],
        )

        all_ids = list(extended_registry.keys())
        key_ids = ["key_1", "key_2", "key_3"]
        context_builder = ContextBuilder(
            persona_registry=extended_registry,
            world_state="Debate on AI's societal impact",
            key_agent_ids=key_ids,
            all_agent_ids=all_ids,
            memory_provider=memory_provider,
            quote_provider=quote_provider,
        )

        work_item = WorkItem(
            id="wi_crowd",
            agent_id="crowd_1",
            round_number=2,
            task_type="crowd",
            payload={"batch_agent_ids": ["crowd_1"]},
            priority=1,
        )
        task = await context_builder.build_task(work_item)

        # Crowd agent should get quotes from key agents (key_agent_ids[:2])
        # The section header may differ for crowd agents — check for quote content
        context_lower = task.context.lower()
        has_key_agent_ref = (
            "alice" in context_lower or "bob" in context_lower
        )
        assert has_key_agent_ref, (
            f"Expected key agent name in crowd context, got:\n{task.context}"
        )
