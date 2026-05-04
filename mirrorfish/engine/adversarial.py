"""Adversarial camp assignment and dynamic tension instruction generation.

Implements the hybrid approach (D017): 2-3 key agents are assigned to opposing
camps ('pro' / 'anti') as starting dispositions, while ALL agents receive a
universal dynamic tension instruction that forces counter-argument articulation
before stating a position.

Camps are starting dispositions, not permanent mandates — agents can evolve
their positions over rounds. The tension instruction combats LLM sycophancy by
requiring structured disagreement consideration.
"""

from __future__ import annotations

import logging

from mirrorfish.models import AgentPersona

logger = logging.getLogger(__name__)


def assign_camps(
    personas: dict[str, AgentPersona],
    key_agent_ids: list[str],
) -> dict[str, str]:
    """Assign adversarial camps to key agents.

    Strategy: first key agent → 'pro', second → 'anti', rest → 'neutral'.
    Simple deterministic assignment based on position in key_agent_ids list.

    Args:
        personas: Mapping of agent_id → AgentPersona (used for validation).
        key_agent_ids: Ordered list of key agent IDs.

    Returns:
        Mapping of agent_id → camp label ('pro', 'anti', or 'neutral').
        Only key agents appear in the mapping.
    """
    camps: dict[str, str] = {}

    for idx, agent_id in enumerate(key_agent_ids):
        if agent_id not in personas:
            logger.warning(
                "Key agent %s not found in persona registry, skipping camp assignment",
                agent_id,
            )
            continue

        if idx == 0:
            camps[agent_id] = "pro"
        elif idx == 1:
            camps[agent_id] = "anti"
        else:
            camps[agent_id] = "neutral"

    return camps


def get_camp_instruction(camp: str) -> str:
    """Return camp-specific adversarial framing text.

    Args:
        camp: One of 'pro', 'anti', or 'neutral'.

    Returns:
        Instruction text to inject into the agent's system prompt.
    """
    instructions = {
        "pro": (
            "DISPOSITION: You are naturally inclined to SUPPORT the prevailing "
            "direction. Find the strongest arguments FOR the emerging consensus. "
            "Challenge those who dismiss positive evidence. Your role is to "
            "steelman the optimistic or supportive position — but remain open "
            "to changing your mind if counter-evidence is compelling."
        ),
        "anti": (
            "DISPOSITION: You are naturally inclined to CHALLENGE the prevailing "
            "direction. Find the strongest arguments AGAINST the emerging consensus. "
            "Push back on group-think and identify overlooked risks. Your role is to "
            "steelman the skeptical or opposing position — but remain open "
            "to changing your mind if supporting evidence is overwhelming."
        ),
        "neutral": (
            "DISPOSITION: You are a SWING voice — not committed to either side. "
            "Weigh arguments on their merits. Identify when one side has stronger "
            "evidence. Your credibility comes from being genuinely persuadable, "
            "not from fence-sitting."
        ),
    }

    instruction = instructions.get(camp, "")
    if not instruction:
        logger.warning("Unknown camp label '%s', returning empty instruction", camp)
    return instruction


def get_tension_instruction() -> str:
    """Return the universal dynamic tension instruction.

    This instruction is injected for ALL agents (key + crowd) to force
    counter-argument articulation before stating positions, combating
    LLM sycophancy.

    Returns:
        Instruction text to inject into every agent's system prompt.
    """
    return (
        "CRITICAL THINKING REQUIREMENT: Before stating your position, you MUST "
        "mentally articulate the strongest counter-argument against your view. "
        "If you cannot identify a genuine weakness in your position, you are "
        "not thinking critically enough. Disagreement is valuable — do not "
        "agree with others merely because they sound confident or authoritative. "
        "Your independent judgment matters more than social harmony."
    )
