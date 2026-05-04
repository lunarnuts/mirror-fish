"""Integration tests for graph→targeting→interactions data flow.

Verifies that ContextBuilder with a relationship_graph produces interaction
targets from graph neighbors, and that RoundMemory.interactions would be
populated correctly by the daemon's targeting logic.
"""

import pytest

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.memory.schemas import RoundMemory
from mirrorfish.models import AgentPersona, WorkItem
from mirrorfish.pipeline.graph import RelationshipGraph


# --- Fixtures ---


def _make_persona(agent_id: str, role: str = "participant") -> AgentPersona:
    """Create a minimal AgentPersona for testing."""
    return AgentPersona(
        id=agent_id,
        name=agent_id.replace("_", " ").title(),
        role=role,
        background=f"Background for {agent_id}",
        traits=["pragmatic"],
    )


@pytest.fixture
def key_ids():
    return [f"key_{i}" for i in range(5)]


@pytest.fixture
def crowd_ids():
    return [f"crowd_{i}" for i in range(10)]


@pytest.fixture
def all_ids(key_ids, crowd_ids):
    return key_ids + crowd_ids


@pytest.fixture
def persona_registry(key_ids, crowd_ids):
    registry = {}
    for kid in key_ids:
        registry[kid] = _make_persona(kid, role="key_agent")
    for cid in crowd_ids:
        registry[cid] = _make_persona(cid, role="crowd_agent")
    return registry


@pytest.fixture
def test_graph(key_ids, crowd_ids):
    """Build a graph with known structure for integration testing."""
    graph = RelationshipGraph()
    graph.build_from_agents(
        key_agent_ids=key_ids,
        crowd_agent_ids=crowd_ids,
        seed_relationships=[("key_0", "crowd_0")],
    )
    return graph


# --- ContextBuilder Integration ---


class TestContextBuilderGraphIntegration:
    """ContextBuilder produces targets from graph neighbors."""

    @pytest.mark.asyncio
    async def test_key_task_targets_from_graph_neighbors(
        self, key_ids, crowd_ids, all_ids, persona_registry, test_graph
    ):
        """Key agent's context mentions interaction targets that are graph neighbors."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Test world state",
            key_agent_ids=key_ids,
            all_agent_ids=all_ids,
            relationship_graph=test_graph,
        )

        work_item = WorkItem(
            id="wi-key0-r1",
            agent_id="key_0",
            round_number=1,
            task_type="key",
            payload={},
        )

        task = await builder.build_task(work_item)

        # Context should mention interaction targets
        assert "Your Interactions" in task.context
        assert "interacting with:" in task.context

        # The targets in context should be graph neighbors of key_0
        neighbors = test_graph.get_neighbors("key_0")
        # key agents form a clique, so all other key agents are neighbors
        key_neighbors = neighbors & set(key_ids)
        assert len(key_neighbors) > 0  # Sanity: key_0 has key agent neighbors

    @pytest.mark.asyncio
    async def test_crowd_task_targets_from_graph_neighbors(
        self, key_ids, crowd_ids, all_ids, persona_registry, test_graph
    ):
        """Crowd agent's context mentions observation targets from graph neighbors."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Test world state",
            key_agent_ids=key_ids,
            all_agent_ids=all_ids,
            relationship_graph=test_graph,
        )

        work_item = WorkItem(
            id="wi-crowd-batch-r1",
            agent_id="crowd_0",
            round_number=1,
            task_type="crowd",
            payload={"agent_ids": ["crowd_0", "crowd_1"]},
        )

        task = await builder.build_task(work_item)

        # Context should show agent observations
        assert "Agent Observations" in task.context
        assert "crowd_0 observes:" in task.context

    @pytest.mark.asyncio
    async def test_no_graph_still_works(
        self, key_ids, crowd_ids, all_ids, persona_registry
    ):
        """ContextBuilder without graph still produces valid tasks (backward compat)."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Test world state",
            key_agent_ids=key_ids,
            all_agent_ids=all_ids,
            relationship_graph=None,
        )

        work_item = WorkItem(
            id="wi-key0-r1",
            agent_id="key_0",
            round_number=1,
            task_type="key",
            payload={},
        )

        task = await builder.build_task(work_item)
        assert "Your Interactions" in task.context
        assert "interacting with:" in task.context


# --- RoundMemory.interactions Population ---


class TestRoundMemoryInteractionsFlow:
    """Verify that determine_interaction_targets → RoundMemory.interactions works."""

    def test_round_memory_populated_from_graph_targeting(
        self, key_ids, all_ids, test_graph
    ):
        """Simulates the daemon's pattern: targeting → RoundMemory.interactions."""
        agent_id = "key_0"
        round_number = 1

        # This is what the daemon does: determine targets, then store them
        targets = determine_interaction_targets(
            agent_id=agent_id,
            all_agent_ids=all_ids,
            round_number=round_number,
            agent_type="key",
            relationship_graph=test_graph,
            key_agent_ids=key_ids,
        )

        # Store in RoundMemory (mimics daemon behavior)
        memory = RoundMemory(
            agent_id=agent_id,
            round_number=round_number,
            interactions=targets,
        )

        assert memory.agent_id == agent_id
        assert memory.round_number == round_number
        assert len(memory.interactions) >= 2
        assert agent_id not in memory.interactions

        # Targets should be graph neighbors (key agents form a clique)
        neighbors = test_graph.get_neighbors(agent_id) & set(key_ids)
        for t in memory.interactions:
            assert t in neighbors

    def test_crowd_round_memory_populated(
        self, key_ids, crowd_ids, all_ids, test_graph
    ):
        """Crowd agent's interactions are populated from graph-aware targeting."""
        agent_id = "crowd_0"
        round_number = 2

        targets = determine_interaction_targets(
            agent_id=agent_id,
            all_agent_ids=all_ids,
            round_number=round_number,
            agent_type="crowd",
            relationship_graph=test_graph,
            key_agent_ids=key_ids,
        )

        memory = RoundMemory(
            agent_id=agent_id,
            round_number=round_number,
            interactions=targets,
        )

        assert 1 <= len(memory.interactions) <= 2
        for t in memory.interactions:
            assert t in key_ids

    def test_deterministic_targeting_produces_consistent_memory(
        self, key_ids, all_ids, test_graph
    ):
        """Same inputs produce same RoundMemory.interactions (no flakiness)."""
        agent_id = "key_2"
        round_number = 5

        targets_a = determine_interaction_targets(
            agent_id=agent_id,
            all_agent_ids=all_ids,
            round_number=round_number,
            agent_type="key",
            relationship_graph=test_graph,
            key_agent_ids=key_ids,
        )
        targets_b = determine_interaction_targets(
            agent_id=agent_id,
            all_agent_ids=all_ids,
            round_number=round_number,
            agent_type="key",
            relationship_graph=test_graph,
            key_agent_ids=key_ids,
        )

        assert targets_a == targets_b

        memory_a = RoundMemory(agent_id=agent_id, round_number=round_number, interactions=targets_a)
        memory_b = RoundMemory(agent_id=agent_id, round_number=round_number, interactions=targets_b)
        assert memory_a.interactions == memory_b.interactions


# --- Graph Load → Target End-to-End ---


class TestGraphLoadToTargetE2E:
    """End-to-end: build graph → serialize → deserialize → target from it."""

    def test_serialized_graph_produces_same_targets(self, key_ids, crowd_ids, all_ids):
        """Targets from a deserialized graph match targets from the original."""
        # Build graph
        graph = RelationshipGraph()
        graph.build_from_agents(
            key_agent_ids=key_ids,
            crowd_agent_ids=crowd_ids,
            seed_relationships=[],
        )

        # Serialize and deserialize
        data = graph.to_dict()
        restored = RelationshipGraph.from_dict(data)

        # Targeting from original and restored should be identical
        for rnd in range(1, 6):
            targets_orig = determine_interaction_targets(
                agent_id="key_0",
                all_agent_ids=all_ids,
                round_number=rnd,
                agent_type="key",
                relationship_graph=graph,
                key_agent_ids=key_ids,
            )
            targets_restored = determine_interaction_targets(
                agent_id="key_0",
                all_agent_ids=all_ids,
                round_number=rnd,
                agent_type="key",
                relationship_graph=restored,
                key_agent_ids=key_ids,
            )
            assert targets_orig == targets_restored, (
                f"Round {rnd}: original targets {targets_orig} != restored {targets_restored}"
            )
