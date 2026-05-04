"""Mid-simulation event injection — LLM-generated disruptive events grounded in web search.

EventInjector monitors simulation stability and injects disruptive events to
prevent premature convergence and test agent adaptability.

Follows the pipeline agent pattern (MEM035/MEM095): synthetic WorkItem with
agent_id='event_injector', fail-safe returns (empty string on any failure).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from mirrorfish.models import AgentTask, WorkItem

if TYPE_CHECKING:
    from mirrorfish.models import RoundState
    from mirrorfish.pipeline.search import SearchProvider
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a scenario disruption engine for opinion simulations.

Generate ONE specific, disruptive event that could shift agent opinions on the given topic.
The event MUST:
- Be specific: include real-sounding names, numbers, organizations, dates
- Be plausible within the current discourse
- Be disruptive: likely to cause agents to reconsider their positions
- Be concise: 200 words maximum

Return ONLY the event description text. No preamble, no meta-commentary.
"""


# ---------------------------------------------------------------------------
# EventInjector
# ---------------------------------------------------------------------------


class EventInjector:
    """Generates and injects disruptive events into a running simulation.

    Monitors stance stability across rounds and fires events either on
    scheduled rounds or when consecutive rounds show no stance drift.

    On any failure, returns empty string and logs WARNING — this is a
    graceful fallback ensuring the simulation continues unaffected.
    """

    def __init__(
        self,
        provider: LLMProvider,
        search_provider: SearchProvider,
        event_rounds: list[int],
        stability_threshold: int,
    ) -> None:
        """Initialize EventInjector.

        Args:
            provider: LLM provider for event generation.
            search_provider: Search provider for grounding events with URLs.
            event_rounds: Explicit round numbers at which to inject events.
            stability_threshold: Number of consecutive rounds with identical
                stance_labels that triggers an injection.
        """
        self._provider = provider
        self._search_provider = search_provider
        self._event_rounds = event_rounds
        self._stability_threshold = stability_threshold

    def should_inject(
        self, round_number: int, round_states: list[RoundState]
    ) -> bool:
        """Determine whether an event should be injected this round.

        Returns True if:
        1. round_number is in the scheduled event_rounds list, OR
        2. The last `stability_threshold` rounds have identical stance_labels
           (indicating the simulation has stagnated).

        Handles missing/None stance_labels gracefully — treats them as
        'no data' rather than 'stable'.

        Args:
            round_number: Current round number.
            round_states: History of completed round states.

        Returns:
            True if an event should be injected.
        """
        # Check scheduled rounds
        if round_number in self._event_rounds:
            return True

        # Check stability — need at least stability_threshold rounds of history
        if len(round_states) < self._stability_threshold:
            return False

        recent = round_states[-self._stability_threshold:]

        # All recent rounds must have non-None stance_labels for stability check
        for rs in recent:
            if rs.stance_labels is None:
                return False

        # Check if all stance_labels are identical (stagnation)
        first_labels = recent[0].stance_labels
        for rs in recent[1:]:
            if rs.stance_labels != first_labels:
                return False

        return True

    async def generate_event(self, topic: str, round_number: int) -> str:
        """Generate a disruptive event via LLM, grounded in web search.

        Constructs a synthetic WorkItem (pipeline agent pattern), calls the
        LLM provider to generate event text, then grounds it with search
        results (URLs/citations).

        Args:
            topic: The simulation topic for context.
            round_number: Current round number (observability).

        Returns:
            Event description text with citations, or empty string on failure.
        """
        try:
            # Build synthetic WorkItem (pipeline agent pattern)
            work_item = WorkItem(
                id=f"event-gen-r{round_number}",
                agent_id="event_injector",
                round_number=round_number,
                task_type="key",
                payload={"topic": topic},
            )

            context = (
                f"Topic: {topic}\n\n"
                f"Generate a specific, disruptive event related to this topic "
                f"that would force participants to reconsider their positions."
            )

            task = AgentTask(
                work_item=work_item,
                context=context,
                system_prompt=_SYSTEM_PROMPT,
            )

            response = await self._provider.generate(task)
            event_text = response.content.strip()

            if not event_text:
                logger.warning(
                    "Event generation returned empty content (round_number=%d)",
                    round_number,
                )
                return ""

            # Truncate to 200 words if LLM exceeded limit
            words = event_text.split()
            if len(words) > 200:
                event_text = " ".join(words[:200])

            # Ground with search results
            search_query = f"{topic} {' '.join(event_text.split()[:10])}"
            search_results = await self._search_provider.search(
                search_query, num_results=3
            )

            if search_results:
                citations = "\n".join(
                    f"- [{r.title}]({r.url})" for r in search_results
                )
                final_text = f"{event_text}\n\nSources:\n{citations}"
            else:
                final_text = f"{event_text}\n\n[Note: ungrounded — no search results available]"

            logger.debug(
                "Event generated successfully (round_number=%d, words=%d, sources=%d)",
                round_number,
                len(event_text.split()),
                len(search_results),
            )
            return final_text

        except Exception:
            logger.warning(
                "Event generation failed (round_number=%d)",
                round_number,
                exc_info=True,
            )
            return ""

    async def maybe_inject(
        self, round_number: int, round_states: list[RoundState], topic: str
    ) -> str:
        """Orchestrate event injection: check trigger, generate if needed.

        Args:
            round_number: Current round number.
            round_states: History of completed round states.
            topic: The simulation topic.

        Returns:
            Event text if injected, empty string otherwise.
        """
        if not self.should_inject(round_number, round_states):
            return ""

        return await self.generate_event(topic, round_number)
