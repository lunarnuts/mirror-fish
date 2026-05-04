"""Tests for mirrorfish.engine.interaction — interaction targeting logic."""

import pytest

from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.pipeline.graph import RelationshipGraph


# --- Fixtures ---

KEY_AGENTS = [f"key_{i}" for i in range(10)]
CROWD_AGENTS = [f"crowd_{i}" for i in range(20)]
ALL_AGENTS = KEY_AGENTS + CROWD_AGENTS


class TestKeyAgentTargeting:
    """Key agents should get 2-3 interaction partners from other key agents."""

    def test_returns_2_or_3_targets(self):
        """Key agents always get 2-3 targets."""
        for agent_id in KEY_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )
            assert 2 <= len(targets) <= 3, (
                f"Expected 2-3 targets for {agent_id}, got {len(targets)}"
            )

    def test_no_self_targeting(self):
        """Key agents never target themselves."""
        for round_number in range(1, 20):
            for agent_id in KEY_AGENTS:
                targets = determine_interaction_targets(
                    agent_id=agent_id,
                    all_agent_ids=ALL_AGENTS,
                    round_number=round_number,
                    agent_type="key",
                    key_agent_ids=KEY_AGENTS,
                )
                assert agent_id not in targets

    def test_targets_are_from_key_agents(self):
        """Key agents only target other key agents."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=ALL_AGENTS,
            round_number=1,
            agent_type="key",
            key_agent_ids=KEY_AGENTS,
        )
        for t in targets:
            assert t in KEY_AGENTS


class TestCrowdAgentTargeting:
    """Crowd agents should observe 1-2 key agents."""

    def test_returns_1_or_2_targets(self):
        """Crowd agents always get 1-2 key agent targets."""
        for agent_id in CROWD_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="crowd",
                key_agent_ids=KEY_AGENTS,
            )
            assert 1 <= len(targets) <= 2, (
                f"Expected 1-2 targets for {agent_id}, got {len(targets)}"
            )

    def test_no_self_targeting(self):
        """Crowd agents never target themselves."""
        for agent_id in CROWD_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="crowd",
                key_agent_ids=KEY_AGENTS,
            )
            assert agent_id not in targets

    def test_targets_are_key_agents(self):
        """Crowd agents only observe key agents."""
        for agent_id in CROWD_AGENTS[:5]:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=3,
                agent_type="crowd",
                key_agent_ids=KEY_AGENTS,
            )
            for t in targets:
                assert t in KEY_AGENTS


class TestDeterminism:
    """Same inputs must produce same outputs (seeded RNG)."""

    def test_same_round_same_agent_is_deterministic(self):
        """Calling twice with identical args returns identical results."""
        result_a = determine_interaction_targets(
            agent_id="key_3",
            all_agent_ids=ALL_AGENTS,
            round_number=5,
            agent_type="key",
            key_agent_ids=KEY_AGENTS,
        )
        result_b = determine_interaction_targets(
            agent_id="key_3",
            all_agent_ids=ALL_AGENTS,
            round_number=5,
            agent_type="key",
            key_agent_ids=KEY_AGENTS,
        )
        assert result_a == result_b

    def test_different_rounds_produce_different_targets(self):
        """Targets should vary across rounds (not identical every time)."""
        results = set()
        for round_number in range(1, 20):
            targets = determine_interaction_targets(
                agent_id="key_0",
                all_agent_ids=ALL_AGENTS,
                round_number=round_number,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )
            results.add(tuple(sorted(targets)))

        # With 10 key agents and random selection of 2-3, across 19 rounds
        # we should see multiple different target sets
        assert len(results) > 1, "Targets should vary across rounds"

    def test_different_agents_same_round_differ(self):
        """Different agents in the same round should get different targets."""
        results = set()
        for agent_id in KEY_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )
            results.add(tuple(sorted(targets)))

        # With 10 agents, very unlikely all get same targets
        assert len(results) > 1


class TestEdgeCases:
    """Edge cases: few agents, missing agents, etc."""

    def test_fewer_key_agents_than_requested(self):
        """If only 1 other key agent, returns just that one."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=["key_0", "key_1"],
            round_number=1,
            agent_type="key",
            key_agent_ids=["key_0", "key_1"],
        )
        assert targets == ["key_1"]

    def test_single_agent_returns_empty(self):
        """If agent is the only one, returns empty list."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=["key_0"],
            round_number=1,
            agent_type="key",
            key_agent_ids=["key_0"],
        )
        assert targets == []

    def test_crowd_with_no_key_agents_returns_empty(self):
        """Crowd agent with empty key_agent_ids returns empty."""
        targets = determine_interaction_targets(
            agent_id="crowd_0",
            all_agent_ids=["crowd_0"],
            round_number=1,
            agent_type="crowd",
            key_agent_ids=[],
        )
        assert targets == []

    def test_invalid_agent_id_raises(self):
        """Agent ID not in all_agent_ids raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            determine_interaction_targets(
                agent_id="nonexistent",
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )

    def test_key_agent_ids_none_fallback(self):
        """When key_agent_ids is None, all_agent_ids is used as the pool."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=KEY_AGENTS,
            round_number=1,
            agent_type="key",
            key_agent_ids=None,
        )
        assert 2 <= len(targets) <= 3
        assert "key_0" not in targets
        for t in targets:
            assert t in KEY_AGENTS


# --- Graph-Aware Targeting Tests ---


class TestGraphAwareTargeting:
    """Tests for graph-neighbor preference in interaction targeting."""

    @pytest.fixture
    def key_ids(self):
        return [f"key_{i}" for i in range(10)]

    @pytest.fixture
    def crowd_ids(self):
        return [f"crowd_{i}" for i in range(20)]

    @pytest.fixture
    def all_ids(self, key_ids, crowd_ids):
        return key_ids + crowd_ids

    @pytest.fixture
    def graph_with_known_edges(self, key_ids, crowd_ids):
        """Build a graph where key_0 is connected to key_1, key_2, key_3 only
        (among key agents), and crowd_0 is connected to key_0 and key_1."""
        graph = RelationshipGraph()
        for k in key_ids:
            graph.add_node(k)
        for c in crowd_ids:
            graph.add_node(c)
        # Key_0's neighbors among key agents: key_1, key_2, key_3
        graph.add_edge("key_0", "key_1")
        graph.add_edge("key_0", "key_2")
        graph.add_edge("key_0", "key_3")
        # Crowd_0's neighbors: key_0 and key_1
        graph.add_edge("crowd_0", "key_0")
        graph.add_edge("crowd_0", "key_1")
        return graph

    def test_prefers_graph_neighbors_key_agent(self, key_ids, all_ids, graph_with_known_edges):
        """Key agent targets should come from graph neighbors when available."""
        # key_0 is connected to key_1, key_2, key_3 — targets should be from those
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=all_ids,
            round_number=1,
            agent_type="key",
            relationship_graph=graph_with_known_edges,
            key_agent_ids=key_ids,
        )
        assert 2 <= len(targets) <= 3
        # With 3 neighbors and requesting 2-3, all targets should be neighbors
        neighbors = {"key_1", "key_2", "key_3"}
        for t in targets:
            assert t in neighbors, (
                f"Expected target from neighbors {neighbors}, got {t}"
            )

    def test_prefers_graph_neighbors_crowd_agent(self, key_ids, all_ids, graph_with_known_edges):
        """Crowd agent targets should be graph-connected key agents."""
        # crowd_0 is connected to key_0 and key_1
        targets = determine_interaction_targets(
            agent_id="crowd_0",
            all_agent_ids=all_ids,
            round_number=1,
            agent_type="crowd",
            relationship_graph=graph_with_known_edges,
            key_agent_ids=key_ids,
        )
        assert 1 <= len(targets) <= 2
        # All targets should be from neighbors that are key agents
        neighbors = {"key_0", "key_1"}
        for t in targets:
            assert t in neighbors, (
                f"Expected target from neighbors {neighbors}, got {t}"
            )

    def test_fallback_when_insufficient_neighbors(self, key_ids, all_ids):
        """Agent with only 1 key-agent neighbor gets supplemented from random pool."""
        graph = RelationshipGraph()
        for aid in all_ids:
            graph.add_node(aid)
        # key_5 only connected to key_6 (among key agents)
        graph.add_edge("key_5", "key_6")

        # Collect targets over multiple rounds — at least one should include non-neighbor
        all_targets_sets = set()
        for rnd in range(1, 30):
            targets = determine_interaction_targets(
                agent_id="key_5",
                all_agent_ids=all_ids,
                round_number=rnd,
                agent_type="key",
                relationship_graph=graph,
                key_agent_ids=key_ids,
            )
            # Always get 2-3 targets despite only 1 neighbor
            assert 2 <= len(targets) <= 3
            # key_6 should usually be in there (the one neighbor)
            all_targets_sets.update(targets)

        # Must have gotten targets beyond key_6 (supplement from random)
        assert len(all_targets_sets) > 1

    def test_fallback_when_agent_not_in_graph(self, key_ids, all_ids):
        """Agent missing from graph falls back to random targeting."""
        graph = RelationshipGraph()
        # Only add key_0 through key_4, leaving key_5-key_9 absent
        for i in range(5):
            graph.add_node(f"key_{i}")

        # key_7 is not in graph — should fall back to random
        targets = determine_interaction_targets(
            agent_id="key_7",
            all_agent_ids=all_ids,
            round_number=1,
            agent_type="key",
            relationship_graph=graph,
            key_agent_ids=key_ids,
        )
        assert 2 <= len(targets) <= 3
        assert "key_7" not in targets
        for t in targets:
            assert t in key_ids

    def test_graph_aware_determinism(self, key_ids, all_ids, graph_with_known_edges):
        """Same inputs produce same outputs with graph-aware targeting."""
        result_a = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=all_ids,
            round_number=7,
            agent_type="key",
            relationship_graph=graph_with_known_edges,
            key_agent_ids=key_ids,
        )
        result_b = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=all_ids,
            round_number=7,
            agent_type="key",
            relationship_graph=graph_with_known_edges,
            key_agent_ids=key_ids,
        )
        assert result_a == result_b

    def test_graph_none_preserves_original_behavior(self, key_ids, all_ids):
        """Explicit regression: None graph = old random behavior (no crash)."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=all_ids,
            round_number=1,
            agent_type="key",
            relationship_graph=None,
            key_agent_ids=key_ids,
        )
        assert 2 <= len(targets) <= 3
        assert "key_0" not in targets
        for t in targets:
            assert t in key_ids

        # Crowd agent with None graph
        crowd_targets = determine_interaction_targets(
            agent_id="crowd_0",
            all_agent_ids=all_ids,
            round_number=1,
            agent_type="crowd",
            relationship_graph=None,
            key_agent_ids=key_ids,
        )
        assert 1 <= len(crowd_targets) <= 2
        for t in crowd_targets:
            assert t in key_ids
