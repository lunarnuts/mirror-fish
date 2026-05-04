"""Memory provider factories — produces async callables for ContextBuilder.

The factory creates closures that match provider signatures:
    MemoryProvider: Callable[[str, int], Awaitable[str]]
    QuoteProvider:  Callable[[str, int, list[str]], Awaitable[str]]

MemoryProvider (create_memory_provider):
1. Returns "" for round 1 (no prior memory)
2. Reads prior rounds from MemoryStore
3. Reads existing summary from MemoryStore
4. Calls SlidingWindow.get_window() to compress into AgentMemory
5. Formats AgentMemory into a prompt-friendly string
6. Returns "" on any failure (logs WARNING)

QuoteProvider (create_quote_provider):
1. Returns "" for round <= 1 or empty targets
2. Reads targets' prior-round opinions from MemoryStore
3. Scores by confidence divergence from requester
4. Selects up to 3 quotes, formats as attributed markdown
5. Returns "" on any failure (logs WARNING)
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from mirrorfish.memory.schemas import AgentMemory, RoundMemory
from mirrorfish.memory.sliding_window import SlidingWindow
from mirrorfish.memory.store import MemoryStore
from mirrorfish.models import AgentPersona

logger = logging.getLogger(__name__)

# Type alias for the quote provider callable
QuoteProvider = Callable[[str, int, list[str]], Awaitable[str]] | None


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


def create_quote_provider(
    store: MemoryStore,
    persona_registry: dict[str, AgentPersona],
) -> Callable[[str, int, list[str]], Awaitable[str]]:
    """Create an async quote provider callable for cross-agent argument injection.

    Args:
        store: MemoryStore instance for reading round data.
        persona_registry: Mapping of agent_id → AgentPersona for display names.

    Returns:
        An async callable(agent_id, round_number, interaction_targets) → str
        that produces a markdown block of opposing quotes from prior round.
    """

    async def quote_provider(
        agent_id: str, round_number: int, interaction_targets: list[str]
    ) -> str:
        """Retrieve and format opposing quotes from targets' prior round.

        Returns empty string for round <= 1, empty targets, or on any failure.
        """
        try:
            # No quotes for first round or empty target list
            if round_number <= 1 or not interaction_targets:
                return ""

            prior_round = round_number - 1

            # Read the requester's own confidence for divergence scoring
            requester_data = store.read_round(agent_id, prior_round)
            requester_confidence = 0.5  # default
            if requester_data and requester_data.opinion:
                requester_confidence = requester_data.opinion.confidence

            # Read targets' prior-round data
            candidates: list[tuple[str, RoundMemory]] = []
            for target_id in interaction_targets:
                # Never include the requester's own opinion
                if target_id == agent_id:
                    continue
                target_data = store.read_round(target_id, prior_round)
                if target_data is None or target_data.opinion is None:
                    continue
                candidates.append((target_id, target_data))

            if not candidates:
                return ""

            # Score by confidence divergence from requester (descending),
            # then by reasoning length as tiebreaker (longer = more substantive)
            def score_candidate(item: tuple[str, RoundMemory]) -> tuple[float, int]:
                _, data = item
                assert data.opinion is not None  # guaranteed by filter above
                divergence = abs(data.opinion.confidence - requester_confidence)
                reasoning_len = len(data.opinion.reasoning) if data.opinion.reasoning else 0
                return (divergence, reasoning_len)

            candidates.sort(key=score_candidate, reverse=True)

            # Take top 3
            selected = candidates[:3]

            # Format as markdown block with persona name attribution
            lines: list[str] = ["## Arguments From Others", ""]
            for target_id, data in selected:
                # Look up display name from persona registry, fall back to agent_id
                persona = persona_registry.get(target_id)
                if persona:
                    display_name = f"{persona.name} ({persona.role})"
                else:
                    display_name = target_id

                assert data.opinion is not None
                position = data.opinion.position
                confidence = data.opinion.confidence
                lines.append(
                    f'**{display_name}:** "{position}" (confidence: {confidence})'
                )
                lines.append("")

            return "\n".join(lines).strip()

        except Exception as exc:
            logger.warning(
                "Quote retrieval failed agent_id=%s round_number=%d: %s",
                agent_id,
                round_number,
                exc,
            )
            return ""

    return quote_provider
