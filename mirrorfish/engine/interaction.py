"""Interaction targeting — selects which agents interact each round.

Pure function, deterministic per (agent_id, round_number) pair. Uses random
selection for S03; the optional relationship_graph parameter provides forward
compatibility with S08's relationship-aware targeting.
"""

from __future__ import annotations

import random
from typing import Any, Literal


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
        relationship_graph: Optional graph structure for future relationship-
            aware targeting (S08). Ignored in current implementation.
        key_agent_ids: Optional explicit list of key agent IDs. If None,
            defaults to all_agent_ids (assumes all are key agents).

    Returns:
        List of agent IDs this agent interacts with this round.
        - Key agents: 2-3 other key agents (random selection).
        - Crowd agents: 1-2 key agents whose output they observe.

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

    if agent_type == "key":
        return _select_key_targets(agent_id, all_agent_ids, key_agent_ids, rng)
    else:
        return _select_crowd_targets(agent_id, key_agent_ids or all_agent_ids, rng)


def _select_key_targets(
    agent_id: str,
    all_agent_ids: list[str],
    key_agent_ids: list[str] | None,
    rng: random.Random,
) -> list[str]:
    """Key agents interact with 2-3 other key agents."""
    # Pool is other key agents (excluding self)
    pool = key_agent_ids or all_agent_ids
    candidates = [aid for aid in pool if aid != agent_id]

    if not candidates:
        return []

    # Target count: 2-3, capped by available candidates
    target_count = rng.randint(2, 3)
    target_count = min(target_count, len(candidates))

    return rng.sample(candidates, target_count)


def _select_crowd_targets(
    agent_id: str,
    key_agent_ids: list[str],
    rng: random.Random,
) -> list[str]:
    """Crowd agents observe 1-2 key agents."""
    # Exclude self from candidates (in case agent is somehow in key list)
    candidates = [aid for aid in key_agent_ids if aid != agent_id]

    if not candidates:
        return []

    # Target count: 1-2, capped by available candidates
    target_count = rng.randint(1, 2)
    target_count = min(target_count, len(candidates))

    return rng.sample(candidates, target_count)
