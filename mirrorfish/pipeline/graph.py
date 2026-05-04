"""Relationship graph — builds and validates agent connectivity.

The graph guarantees 3-hop reachability via structural invariant:
  - Key agents form a clique (all connected to each other)
  - Each crowd agent connects to 1-2 key agents
  - Result: any crowd→crowd path is crowd→key→key→crowd (≤3 hops)
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import deque

logger = logging.getLogger(__name__)


class RelationshipGraph:
    """Undirected agent connectivity graph with 3-hop reachability validation.

    Edges are stored as dict[str, set[str]] (adjacency list, bidirectional).
    """

    def __init__(self) -> None:
        self._adj: dict[str, set[str]] = {}

    @property
    def nodes(self) -> set[str]:
        """All node IDs in the graph."""
        return set(self._adj.keys())

    @property
    def edge_count(self) -> int:
        """Number of unique undirected edges."""
        return sum(len(neighbors) for neighbors in self._adj.values()) // 2

    def add_node(self, node_id: str) -> None:
        """Ensure a node exists in the graph (idempotent)."""
        if node_id not in self._adj:
            self._adj[node_id] = set()

    def add_edge(self, source: str, target: str) -> None:
        """Add a bidirectional edge between source and target.

        Creates nodes if they don't exist. Self-loops are ignored
        (but the node is still created).
        """
        if source not in self._adj:
            self._adj[source] = set()
        if target not in self._adj:
            self._adj[target] = set()
        if source == target:
            return
        self._adj[source].add(target)
        self._adj[target].add(source)

    def get_neighbors(self, agent_id: str) -> set[str]:
        """Return the set of directly-connected agent IDs.

        Raises:
            KeyError: If agent_id is not in the graph.
        """
        if agent_id not in self._adj:
            raise KeyError(f"Agent '{agent_id}' not in graph")
        return set(self._adj[agent_id])

    def build_from_agents(
        self,
        key_agent_ids: list[str],
        crowd_agent_ids: list[str],
        seed_relationships: list[tuple[str, str]],
    ) -> "RelationshipGraph":
        """Build graph with structural 3-hop guarantee.

        Strategy:
        1. Add all seed_relationships as edges
        2. Connect all key agents in a clique (fully connected)
        3. Each crowd agent connects to 1-2 key agents (deterministic via hash)
        4. Intra-cluster edges: ~20% of crowd pairs within same cluster

        Args:
            key_agent_ids: IDs of key (protagonist) agents.
            crowd_agent_ids: IDs of crowd agents.
            seed_relationships: Existing relationships from seed data.

        Returns:
            self (for chaining).

        Raises:
            ValueError: If both key_agent_ids and crowd_agent_ids are empty.
        """
        if not key_agent_ids and not crowd_agent_ids:
            raise ValueError("Cannot build graph from empty agent lists")

        logger.info(
            "Building relationship graph: %d key agents, %d crowd agents, %d seed relationships",
            len(key_agent_ids),
            len(crowd_agent_ids),
            len(seed_relationships),
        )

        # Ensure all nodes exist
        for agent_id in key_agent_ids:
            self.add_node(agent_id)
        for agent_id in crowd_agent_ids:
            self.add_node(agent_id)

        # 1. Seed relationships
        for source, target in seed_relationships:
            self.add_edge(source, target)

        # 2. Key agent clique
        for i, ka in enumerate(key_agent_ids):
            for kb in key_agent_ids[i + 1 :]:
                self.add_edge(ka, kb)

        # 3. Crowd → key connections (1-2 per crowd agent, deterministic)
        if key_agent_ids:
            for crowd_id in crowd_agent_ids:
                rng = self._seeded_rng(crowd_id)
                num_connections = 1 if len(key_agent_ids) == 1 else rng.randint(1, 2)
                targets = rng.sample(
                    key_agent_ids, min(num_connections, len(key_agent_ids))
                )
                for target in targets:
                    self.add_edge(crowd_id, target)

        # 4. Intra-cluster edges (~20% of crowd pairs within same key-agent cluster)
        if key_agent_ids and crowd_agent_ids:
            self._add_intra_cluster_edges(key_agent_ids, crowd_agent_ids)

        logger.info(
            "Graph built: %d nodes, %d edges",
            len(self._adj),
            self.edge_count,
        )
        return self

    def _add_intra_cluster_edges(
        self, key_agent_ids: list[str], crowd_agent_ids: list[str]
    ) -> None:
        """Add random edges within clusters (crowd agents sharing a key agent)."""
        # Group crowd agents by their first key-agent connection
        clusters: dict[str, list[str]] = {ka: [] for ka in key_agent_ids}
        for crowd_id in crowd_agent_ids:
            # Find the first key agent this crowd agent is connected to
            for ka in key_agent_ids:
                if ka in self._adj.get(crowd_id, set()):
                    clusters[ka].append(crowd_id)
                    break

        # Within each cluster, connect ~20% of pairs
        for ka, members in clusters.items():
            if len(members) < 2:
                continue
            rng = self._seeded_rng(f"cluster-{ka}")
            num_pairs = len(members) * (len(members) - 1) // 2
            target_edges = max(1, int(num_pairs * 0.2))

            # Generate candidate pairs and sample
            pairs = [
                (members[i], members[j])
                for i in range(len(members))
                for j in range(i + 1, len(members))
            ]
            selected = rng.sample(pairs, min(target_edges, len(pairs)))
            for a, b in selected:
                self.add_edge(a, b)

    def validate_connectivity(self, max_hops: int = 3) -> bool:
        """Validate all nodes are reachable from any node within max_hops.

        Uses BFS from every node to verify the diameter constraint.

        Returns:
            True if all nodes reachable within max_hops from every node.

        Raises:
            ValueError: If the graph is empty or any node exceeds max_hops.
        """
        if not self._adj:
            raise ValueError("Cannot validate connectivity of empty graph")

        nodes = list(self._adj.keys())

        # Single node is trivially connected
        if len(nodes) == 1:
            return True

        # BFS from every node — check all others reachable within max_hops
        for start in nodes:
            unreachable = self._find_unreachable(start, max_hops)
            if unreachable:
                raise ValueError(
                    f"Node '{start}' cannot reach {unreachable} within {max_hops} hops"
                )

        return True

    def _find_unreachable(self, start: str, max_hops: int) -> list[str]:
        """BFS from start; return nodes not reached within max_hops."""
        visited: set[str] = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])

        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for neighbor in self._adj.get(node, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

        all_nodes = set(self._adj.keys())
        missing = all_nodes - visited
        return sorted(missing) if missing else []

    def to_dict(self) -> dict:
        """Serialize graph to a JSON-compatible dict.

        Returns:
            {"nodes": [sorted list of node IDs],
             "edges": [[source, target], ...] sorted for determinism}
        """
        nodes = sorted(self._adj.keys())
        edges: list[list[str]] = []
        seen: set[tuple[str, str]] = set()
        for node in nodes:
            for neighbor in sorted(self._adj[node]):
                edge = (min(node, neighbor), max(node, neighbor))
                if edge not in seen:
                    seen.add(edge)
                    edges.append(list(edge))
        edges.sort()
        return {"nodes": nodes, "edges": edges}

    @classmethod
    def from_dict(cls, data: dict) -> "RelationshipGraph":
        """Reconstruct a RelationshipGraph from a serialized dict.

        Args:
            data: Dict with "nodes" (list[str]) and "edges" (list[[src, tgt]]).

        Returns:
            A new RelationshipGraph instance with the same structure.
        """
        graph = cls()
        for node_id in data.get("nodes", []):
            graph.add_node(node_id)
        for edge in data.get("edges", []):
            graph.add_edge(edge[0], edge[1])
        return graph

    def to_markdown(self) -> str:
        """Render graph as human-readable markdown summary.

        Includes node count, edge count, and adjacency listing.
        """
        lines: list[str] = []
        lines.append("# Relationship Graph")
        lines.append("")
        lines.append(f"- **Nodes:** {len(self._adj)}")
        lines.append(f"- **Edges:** {self.edge_count}")
        lines.append("")
        lines.append("## Adjacency")
        lines.append("")

        for node in sorted(self._adj.keys()):
            neighbors = sorted(self._adj[node])
            neighbor_str = ", ".join(neighbors) if neighbors else "(isolated)"
            lines.append(f"- **{node}** → {neighbor_str}")

        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _seeded_rng(seed_value: str) -> random.Random:
        """Create a deterministic RNG from a string seed."""
        seed_int = int(hashlib.sha256(seed_value.encode()).hexdigest()[:8], 16)
        return random.Random(seed_int)
