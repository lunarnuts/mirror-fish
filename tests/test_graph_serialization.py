"""Tests for RelationshipGraph serialization — to_dict() / from_dict() round-trip."""

import pytest

from mirrorfish.pipeline.graph import RelationshipGraph


class TestToDictFromDictRoundTrip:
    """Verify to_dict/from_dict preserves graph structure for various sizes."""

    def test_empty_graph(self):
        """Empty graph (no nodes, no edges) round-trips correctly."""
        graph = RelationshipGraph()
        data = graph.to_dict()
        assert data == {"nodes": [], "edges": []}

        restored = RelationshipGraph.from_dict(data)
        assert restored.nodes == set()
        assert restored.edge_count == 0

    def test_single_node_no_edges(self):
        """Single isolated node preserves through round-trip."""
        graph = RelationshipGraph()
        graph.add_node("alice")
        data = graph.to_dict()

        assert data == {"nodes": ["alice"], "edges": []}

        restored = RelationshipGraph.from_dict(data)
        assert restored.nodes == {"alice"}
        assert restored.edge_count == 0

    def test_two_node_one_edge(self):
        """Two connected nodes round-trip with edge intact."""
        graph = RelationshipGraph()
        graph.add_edge("alice", "bob")
        data = graph.to_dict()

        assert set(data["nodes"]) == {"alice", "bob"}
        assert len(data["edges"]) == 1
        assert sorted(data["edges"][0]) == ["alice", "bob"]

        restored = RelationshipGraph.from_dict(data)
        assert restored.nodes == {"alice", "bob"}
        assert restored.edge_count == 1
        assert "bob" in restored.get_neighbors("alice")
        assert "alice" in restored.get_neighbors("bob")

    def test_small_graph_5_nodes(self):
        """5-node graph preserves all edges and nodes."""
        graph = RelationshipGraph()
        nodes = ["a", "b", "c", "d", "e"]
        edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("a", "e")]
        for n in nodes:
            graph.add_node(n)
        for s, t in edges:
            graph.add_edge(s, t)

        data = graph.to_dict()
        restored = RelationshipGraph.from_dict(data)

        assert restored.nodes == set(nodes)
        assert restored.edge_count == len(edges)
        # Verify specific adjacency
        assert "b" in restored.get_neighbors("a")
        assert "e" in restored.get_neighbors("a")
        assert "c" in restored.get_neighbors("b")

    def test_full_30_agent_graph(self):
        """Build and round-trip a full 30-agent graph (10 key + 20 crowd)."""
        key_ids = [f"key_{i}" for i in range(10)]
        crowd_ids = [f"crowd_{i}" for i in range(20)]

        graph = RelationshipGraph()
        graph.build_from_agents(
            key_agent_ids=key_ids,
            crowd_agent_ids=crowd_ids,
            seed_relationships=[("key_0", "crowd_0"), ("key_1", "crowd_5")],
        )

        original_nodes = graph.nodes
        original_edge_count = graph.edge_count

        data = graph.to_dict()
        restored = RelationshipGraph.from_dict(data)

        assert restored.nodes == original_nodes
        assert restored.edge_count == original_edge_count

    def test_connectivity_preserved_after_round_trip(self):
        """Validate_connectivity still passes after to_dict/from_dict."""
        key_ids = [f"k{i}" for i in range(5)]
        crowd_ids = [f"c{i}" for i in range(10)]

        graph = RelationshipGraph()
        graph.build_from_agents(
            key_agent_ids=key_ids,
            crowd_agent_ids=crowd_ids,
            seed_relationships=[],
        )
        # Original validates
        assert graph.validate_connectivity(max_hops=3) is True

        data = graph.to_dict()
        restored = RelationshipGraph.from_dict(data)
        # Restored also validates
        assert restored.validate_connectivity(max_hops=3) is True

    def test_neighbors_match_after_round_trip(self):
        """Every node's neighbor set is identical after round-trip."""
        graph = RelationshipGraph()
        graph.add_edge("x", "y")
        graph.add_edge("y", "z")
        graph.add_edge("x", "z")

        data = graph.to_dict()
        restored = RelationshipGraph.from_dict(data)

        for node in graph.nodes:
            assert graph.get_neighbors(node) == restored.get_neighbors(node)


class TestToDictDeterminism:
    """to_dict output must be deterministic (sorted)."""

    def test_output_is_sorted(self):
        """Nodes list and edges list are both sorted."""
        graph = RelationshipGraph()
        # Add in reverse order
        for n in reversed(["a", "b", "c", "d"]):
            graph.add_node(n)
        graph.add_edge("d", "a")
        graph.add_edge("c", "b")

        data = graph.to_dict()
        assert data["nodes"] == sorted(data["nodes"])
        assert data["edges"] == sorted(data["edges"])

    def test_repeated_serialization_identical(self):
        """Calling to_dict() multiple times produces identical results."""
        graph = RelationshipGraph()
        graph.add_edge("alpha", "beta")
        graph.add_edge("beta", "gamma")
        graph.add_edge("gamma", "alpha")

        result_a = graph.to_dict()
        result_b = graph.to_dict()
        assert result_a == result_b


class TestFromDictEdgeCases:
    """Edge cases for from_dict deserialization."""

    def test_missing_edges_key(self):
        """from_dict tolerates missing 'edges' key (treats as empty)."""
        data = {"nodes": ["a", "b"]}
        graph = RelationshipGraph.from_dict(data)
        assert graph.nodes == {"a", "b"}
        assert graph.edge_count == 0

    def test_missing_nodes_key(self):
        """from_dict tolerates missing 'nodes' key — edges still create nodes."""
        data = {"edges": [["x", "y"]]}
        graph = RelationshipGraph.from_dict(data)
        assert "x" in graph.nodes
        assert "y" in graph.nodes
        assert graph.edge_count == 1

    def test_empty_dict(self):
        """from_dict on empty dict produces an empty graph."""
        graph = RelationshipGraph.from_dict({})
        assert graph.nodes == set()
        assert graph.edge_count == 0

    def test_duplicate_edges_in_data(self):
        """Duplicate edges in input data are deduplicated."""
        data = {
            "nodes": ["a", "b"],
            "edges": [["a", "b"], ["a", "b"], ["b", "a"]],
        }
        graph = RelationshipGraph.from_dict(data)
        assert graph.edge_count == 1
