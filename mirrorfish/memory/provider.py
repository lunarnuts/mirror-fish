"""Memory provider factory — produces async callables for ContextBuilder.

The factory creates a closure that matches the MemoryProvider signature:
    Callable[[str, int], Awaitable[str]]

Given an agent_id and round_number, the returned callable:
1. Returns "" for round 1 (no prior memory)
2. Reads prior rounds from MemoryStore
3. Reads existing summary from MemoryStore
4. Calls SlidingWindow.get_window() to compress into AgentMemory
5. Formats AgentMemory into a prompt-friendly string
6. Returns "" on any failure (logs WARNING)
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from mirrorfish.memory.schemas import AgentMemory, RoundMemory
from mirrorfish.memory.sliding_window import SlidingWindow
from mirrorfish.memory.store import MemoryStore

logger = logging.getLogger(__name__)


def create_memory_provider(
    store: MemoryStore,
    window: SlidingWindow,
) -> Callable[[str, int], Awaitable[str]]:
    """Create an async memory provider callable for ContextBuilder.

    Args:
        store: MemoryStore instance for reading round data and summaries.
        window: SlidingWindow instance for compressing memory context.

    Returns:
        An async callable(agent_id, round_number) → str that produces
        formatted memory context for an agent at a given round.
    """

    async def memory_provider(agent_id: str, round_number: int) -> str:
        """Retrieve and format agent memory for the given round.

        Returns empty string for round 1 or on any failure.
        """
        try:
            # No prior memory on the first round
            if round_number <= 1:
                return ""

            # Read all prior rounds (rounds < round_number)
            all_rounds = store.read_all_rounds(agent_id)
            prior_rounds = [r for r in all_rounds if r.round_number < round_number]

            if not prior_rounds:
                return ""

            # Read existing summary (may be None)
            summary = store.read_summary(agent_id)

            # Assemble compressed memory via sliding window
            agent_memory = window.get_window(prior_rounds, summary)

            # Format into prompt-friendly string
            formatted = format_agent_memory(agent_memory)

            logger.info(
                "Memory loaded for agent=%s round=%d tokens=%d",
                agent_id,
                round_number,
                agent_memory.token_count,
            )

            return formatted

        except Exception as exc:
            logger.warning(
                "Memory retrieval failed agent_id=%s round_number=%d: %s",
                agent_id,
                round_number,
                exc,
            )
            return ""

    return memory_provider


def format_agent_memory(memory: AgentMemory) -> str:
    """Format AgentMemory into a prompt-friendly string.

    Sections:
    - Opinion Evolution (from summary if present)
    - Interactions Summary (from summary if present)
    - Recent Rounds (raw detail from last N rounds)

    Returns empty string if memory has no meaningful content.
    """
    parts: list[str] = []

    # Section 1: Summary (contains opinion evolution + interactions)
    if memory.summary:
        parts.append("### Prior Context (summarized)")
        parts.append(memory.summary)

    # Section 2: Recent rounds with detail
    if memory.rounds:
        parts.append(f"\n### Recent Rounds ({len(memory.rounds)} of {memory.total_rounds_seen} total)")
        for r in memory.rounds:
            round_parts: list[str] = [f"\n**Round {r.round_number}:**"]

            if r.opinion:
                round_parts.append(
                    f"  Position: {r.opinion.position} "
                    f"(confidence: {r.opinion.confidence:.1f})"
                )
                if r.opinion.reasoning:
                    round_parts.append(f"  Reasoning: {r.opinion.reasoning}")

            if r.interactions:
                round_parts.append(f"  Interactions: {'; '.join(r.interactions)}")

            if r.raw_context:
                round_parts.append(f"  Context: {r.raw_context}")

            parts.append("\n".join(round_parts))

    result = "\n".join(parts)
    return result.strip()
