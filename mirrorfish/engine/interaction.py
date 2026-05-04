"""Interaction targeting — selects which agents interact each round.

Pure function, deterministic per (agent_id, round_number) pair. When a
relationship_graph is provided, prefers graph neighbors over random selection
(graph-aware targeting). Falls back to random when the graph is absent or the
agent is not in the graph.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Literal

logger = logging.getLogger(__name__)


def determine_interaction_targets(
    agent_id: str,
    all_agent_ids: list[str],
    round_number: int,
    agent_type: Literal["key", "crowd"],
    relationship_graph: Any | None = None,
    key_agent_ids: list[str] | None = None,
) -> list[str]:
    """Select interaction targets for an agent in a given round.

    Args:
        agent_id: The agent selecting targets.
        all_agent_ids: All agent IDs in the simulation.
        round_number: Current round number (used as seed component).
        agent_type: Whether the agent is "key" or "crowd".
        relationship_graph: Optional graph with get_neighbors(agent_id) method.
            When provided, targets are preferentially drawn from graph neighbors.
        key_agent_ids: Optional explicit list of key agent IDs. If None,
            defaults to all_agent_ids (assumes all are key agents).

    Returns:
        List of agent IDs this agent interacts with this round.
        - Key agents: 2-3 other key agents (prefer graph neighbors).
        - Crowd agents: 1-2 key agents (prefer graph neighbors that are key).

    Raises:
        ValueError: If agent_id is not in all_agent_ids.
    """
    if agent_id not in all_agent_ids:
        raise ValueError(
            f"agent_id '{agent_id}' not found in all_agent_ids"
        )

    # Deterministic seed: varies per agent and per round.
    # Combine round_number and hash(agent_id) into a single int seed
    # (Python 3.14 only accepts None/int/float/str/bytes/bytearray).
    seed = round_number * 2654435761 + hash(agent_id)
    rng = random.Random(seed)

    # Resolve graph neighbors (empty set when graph is None or agent missing)
    neighbors: set[str] = set()
    if relationship_graph is not None:
        try:
            neighbors = relationship_graph.get_neighbors(agent_id)
        except KeyError:
            logger.warning(
                "agent_id '%s' not found in relationship graph — falling back to random targeting",
                agent_id,
            )

    if agent_type == "key":
        return _select_key_targets(agent_id, all_agent_ids, key_agent_ids, rng, neighbors)
    else:
        return _select_crowd_targets(agent_id, key_agent_ids or all_agent_ids, rng, neighbors)


def _select_key_targets(
    agent_id: str,
    all_agent_ids: list[str],
    key_agent_ids: list[str] | None,
    rng: random.Random,
    neighbors: set[str],
) -> list[str]:
    """Key agents interact with 2-3 other key agents, preferring graph neighbors."""
    # Pool is other key agents (excluding self)
    pool = key_agent_ids or all_agent_ids
    candidates = [aid for aid in pool if aid != agent_id]

    if not candidates:
        return []

    # Target count: 2-3, capped by available candidates
    target_count = rng.randint(2, 3)
    target_count = min(target_count, len(candidates))

    if not neighbors:
        # No graph info — pure random (preserves original behavior)
        return rng.sample(candidates, target_count)

    # Prefer neighbors that are key agents (sorted for determinism)
    neighbor_key = sorted(aid for aid in neighbors if aid in candidates)
    selected: list[str] = []

    if neighbor_key:
        pick_count = min(target_count, len(neighbor_key))
        selected = rng.sample(neighbor_key, pick_count)

    # Supplement with random from remaining pool if needed
    if len(selected) < target_count:
        remaining = [aid for aid in candidates if aid not in selected]
        supplement_count = min(target_count - len(selected), len(remaining))
        if supplement_count > 0:
            selected.extend(rng.sample(remaining, supplement_count))

    return selected


def _select_crowd_targets(
    agent_id: str,
    key_agent_ids: list[str],
    rng: random.Random,
    neighbors: set[str],
) -> list[str]:
    """Crowd agents observe 1-2 key agents, preferring graph neighbors."""
    # Exclude self from candidates (in case agent is somehow in key list)
    candidates = [aid for aid in key_agent_ids if aid != agent_id]

    if not candidates:
        return []

    # Target count: 1-2, capped by available candidates
    target_count = rng.randint(1, 2)
    target_count = min(target_count, len(candidates))

    if not neighbors:
        # No graph info — pure random (preserves original behavior)
        return rng.sample(candidates, target_count)

    # Prefer neighbors that are key agents (sorted for determinism)
    neighbor_key = sorted(aid for aid in neighbors if aid in candidates)
    selected: list[str] = []

    if neighbor_key:
        pick_count = min(target_count, len(neighbor_key))
        selected = rng.sample(neighbor_key, pick_count)

    # Supplement with random from remaining pool if needed
    if len(selected) < target_count:
        remaining = [aid for aid in candidates if aid not in selected]
        supplement_count = min(target_count - len(selected), len(remaining))
        if supplement_count > 0:
            selected.extend(rng.sample(remaining, supplement_count))

    return selected
