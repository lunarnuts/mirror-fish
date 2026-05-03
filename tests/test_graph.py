"""Tests for mirrorfish.pipeline.graph — RelationshipGraph construction and validation."""

from __future__ import annotations

import pytest

from mirrorfish.pipeline.graph import RelationshipGraph


class TestAddEdge:
    """Basic edge/node operations."""

    def test_add_edge_creates_bidirectional(self):
        g = RelationshipGraph()
        g.add_edge("a", "b")
        assert "b" in g.get_neighbors("a")
        assert "a" in g.get_neighbors("b")

    def test_add_edge_self_loop_ignored(self):
        g = RelationshipGraph()
        g.add_edge("a", "a")
        assert g.get_neighbors("a") == set()

    def test_add_edge_creates_nodes(self):
        g = RelationshipGraph()
        g.add_edge("x", "y")
        assert "x" in g.nodes
        assert "y" in g.nodes


class TestGetNeighbors:
    """get_neighbors correctness and error handling."""

    def test_returns_correct_adjacency(self):
        g = RelationshipGraph()
        g.add_edge("a", "b")
        g.add_edge("a", "c")
        g.add_edge("b", "d")
        assert g.get_neighbors("a") == {"b", "c"}
        assert g.get_neighbors("b") == {"a", "d"}

    def test_unknown_agent_raises_keyerror(self):
        g = RelationshipGraph()
        g.add_edge("a", "b")
        with pytest.raises(KeyError, match="not-in-graph"):
            g.get_neighbors("not-in-graph")

    def test_isolated_node_returns_empty_set(self):
        g = RelationshipGraph()
        g.add_node("lone")
        assert g.get_neighbors("lone") == set()


class TestBuildFromAgents:
    """build_from_agents graph construction."""

    def test_small_graph_validates_3_hops(self):
        """5 key + 10 crowd → structurally guaranteed 3-hop connectivity."""
        g = RelationshipGraph()
        key_ids = [f"key-{i}" for i in range(5)]
        crowd_ids = [f"crowd-{i}" for i in range(10)]

        g.build_from_agents(key_ids, crowd_ids, [])
        assert g.validate_connectivity(max_hops=3) is True

    def test_key_agents_form_clique(self):
        g = RelationshipGraph()
        key_ids = ["alice", "bob", "carol"]
        g.build_from_agents(key_ids, [], [])

        # Every key agent connected to every other
        for ka in key_ids:
            neighbors = g.get_neighbors(ka)
            for other in key_ids:
                if other != ka:
                    assert other in neighbors

    def test_crowd_connects_to_key_agents(self):
        g = RelationshipGraph()
        key_ids = ["key-a", "key-b", "key-c"]
        crowd_ids = ["crowd-1", "crowd-2", "crowd-3"]
        g.build_from_agents(key_ids, crowd_ids, [])

        for crowd in crowd_ids:
            neighbors = g.get_neighbors(crowd)
            key_neighbors = neighbors & set(key_ids)
            assert len(key_neighbors) >= 1, f"{crowd} has no key agent connection"

    def test_seed_relationships_included(self):
        g = RelationshipGraph()
        key_ids = ["alpha", "beta"]
        g.build_from_agents(key_ids, [], [("alpha", "beta")])
        assert "beta" in g.get_neighbors("alpha")

    def test_deterministic_across_calls(self):
        """Same inputs → same graph edges."""
        key_ids = [f"k{i}" for i in range(3)]
        crowd_ids = [f"c{i}" for i in range(5)]

        g1 = RelationshipGraph()
        g1.build_from_agents(key_ids, crowd_ids, [])

        g2 = RelationshipGraph()
        g2.build_from_agents(key_ids, crowd_ids, [])

        for node in g1.nodes:
            assert g1.get_neighbors(node) == g2.get_neighbors(node)

    def test_structural_guarantee_large_graph(self):
        """20 key + 100 crowd always satisfies 3-hop."""
        g = RelationshipGraph()
        key_ids = [f"key-{i}" for i in range(20)]
        crowd_ids = [f"crowd-{i}" for i in range(100)]
        g.build_from_agents(key_ids, crowd_ids, [])
        assert g.validate_connectivity(max_hops=3) is True

    def test_single_key_no_crowd(self):
        g = RelationshipGraph()
        g.build_from_agents(["solo"], [], [])
        assert g.validate_connectivity(max_hops=3) is True

    def test_single_key_with_crowd(self):
        """All crowd connect to the single key → 2-hop max."""
        g = RelationshipGraph()
        g.build_from_agents(["hub"], [f"spoke-{i}" for i in range(5)], [])
        assert g.validate_connectivity(max_hops=3) is True


class TestValidateConnectivity:
    """validate_connectivity BFS validation."""

    def test_single_node_trivially_connected(self):
        g = RelationshipGraph()
        g.add_node("only")
        assert g.validate_connectivity(max_hops=3) is True

    def test_connected_pair(self):
        g = RelationshipGraph()
        g.add_edge("a", "b")
        assert g.validate_connectivity(max_hops=1) is True

    def test_linear_chain_exceeds_hops(self):
        """a-b-c-d-e: a→e requires 4 hops, should fail at max_hops=3."""
        g = RelationshipGraph()
        g.add_edge("a", "b")
        g.add_edge("b", "c")
        g.add_edge("c", "d")
        g.add_edge("d", "e")

        with pytest.raises(ValueError, match="cannot reach"):
            g.validate_connectivity(max_hops=3)

    def test_isolated_node_raises_error(self):
        """Graph with an isolated node → fails validation with node ID."""
        g = RelationshipGraph()
        g.add_edge("a", "b")
        g.add_node("isolated")

        with pytest.raises(ValueError, match="isolated"):
            g.validate_connectivity(max_hops=3)


class TestNegativeCases:
    """Error cases specified in task plan."""

    def test_empty_agent_list_raises_valueerror(self):
        g = RelationshipGraph()
        with pytest.raises(ValueError, match="empty"):
            g.build_from_agents([], [], [])

    def test_empty_graph_validate_raises_valueerror(self):
        g = RelationshipGraph()
        with pytest.raises(ValueError, match="empty"):
            g.validate_connectivity()


class TestToMarkdown:
    """to_markdown produces readable output."""

    def test_renders_header_and_stats(self):
        g = RelationshipGraph()
        g.add_edge("alice", "bob")
        g.add_edge("alice", "carol")

        md = g.to_markdown()
        assert "# Relationship Graph" in md
        assert "**Nodes:** 3" in md
        assert "**Edges:** 2" in md

    def test_renders_adjacency_list(self):
        g = RelationshipGraph()
        g.add_edge("alpha", "beta")

        md = g.to_markdown()
        assert "**alpha**" in md
        assert "beta" in md
        assert "**beta**" in md
        assert "alpha" in md

    def test_empty_after_build_still_works(self):
        """Single node → no crash in to_markdown."""
        g = RelationshipGraph()
        g.add_node("lonely")
        md = g.to_markdown()
        assert "lonely" in md
        assert "(isolated)" in md
