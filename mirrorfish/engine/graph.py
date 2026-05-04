"""RelationshipGraphV2 — directed typed relationship graph for the v2 engine.

Supports alliance detection, neighbor computation, edge-type filtering,
and deterministic serialization. Alliance (private-message eligibility) is
defined as connection by an `enables` or `employs` edge in *either* direction.
"""

from __future__ import annotations

from mirrorfish.models_v2 import GraphEdge

# Edge types that grant allied (private-message) trust.
_ALLIED_EDGE_TYPES: frozenset[str] = frozenset({"enables", "employs"})


class RelationshipGraphV2:
    """Directed typed graph with trust-level semantics.

    Nodes are agent IDs (strings). Edges are ``GraphEdge`` Pydantic models
    carrying source, target, type, weight, and metadata.
    """

    def __init__(self) -> None:
        self._nodes: set[str] = set()
        self._edges: list[GraphEdge] = []

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_node(self, agent_id: str) -> None:
        """Add an agent node. Idempotent — adding an existing node is a no-op."""
        self._nodes.add(agent_id)

    def add_edge(self, edge: GraphEdge) -> None:
        """Add a directed edge. Source and target must already be nodes.

        Raises:
            KeyError: If source_id or target_id is not in the graph.
        """
        if edge.source_id not in self._nodes:
            raise KeyError(
                f"Source node '{edge.source_id}' not in graph"
            )
        if edge.target_id not in self._nodes:
            raise KeyError(
                f"Target node '{edge.target_id}' not in graph"
            )
        self._edges.append(edge)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def nodes(self) -> set[str]:
        """All node IDs in the graph."""
        return set(self._nodes)

    @property
    def edge_count(self) -> int:
        """Total number of directed edges."""
        return len(self._edges)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_allies(self, agent_id: str) -> set[str]:
        """Return agents connected to *agent_id* by an allied edge (either direction).

        Allied edge types: ``enables``, ``employs``.
        """
        allies: set[str] = set()
        for edge in self._edges:
            if edge.edge_type not in _ALLIED_EDGE_TYPES:
                continue
            if edge.source_id == agent_id:
                allies.add(edge.target_id)
            elif edge.target_id == agent_id:
                allies.add(edge.source_id)
        return allies

    def get_private_message_recipients(self, agent_id: str) -> set[str]:
        """Return agents eligible to receive private messages from *agent_id*.

        Currently identical to :meth:`get_allies` — separated for future
        extension (e.g. one-way confidentiality).
        """
        return self.get_allies(agent_id)

    def get_edges_for(
        self, agent_id: str, edge_type: str | None = None
    ) -> list[GraphEdge]:
        """Return outgoing edges from *agent_id*, optionally filtered by type."""
        results: list[GraphEdge] = []
        for edge in self._edges:
            if edge.source_id != agent_id:
                continue
            if edge_type is not None and edge.edge_type != edge_type:
                continue
            results.append(edge)
        return results

    def get_neighbors(self, agent_id: str) -> set[str]:
        """Return all agents directly connected to *agent_id* (any direction)."""
        neighbors: set[str] = set()
        for edge in self._edges:
            if edge.source_id == agent_id:
                neighbors.add(edge.target_id)
            elif edge.target_id == agent_id:
                neighbors.add(edge.source_id)
        return neighbors

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Deterministic serialization: nodes sorted, edges sorted by
        (source_id, target_id, edge_type).
        """
        sorted_edges = sorted(
            self._edges,
            key=lambda e: (e.source_id, e.target_id, e.edge_type),
        )
        return {
            "nodes": sorted(self._nodes),
            "edges": [e.model_dump() for e in sorted_edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> RelationshipGraphV2:
        """Reconstruct a graph from the output of :meth:`to_dict`."""
        graph = cls()
        for node in data["nodes"]:
            graph.add_node(node)
        for edge_data in data["edges"]:
            graph.add_edge(GraphEdge(**edge_data))
        return graph
