"""Stance extraction — LLM-based semantic labeling of agent positions.

Replaces naive 50-char truncation with 5-10 word semantic labels produced
by an LLM, enabling meaningful convergence clustering.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from mirrorfish.models import AgentTask, Opinion, WorkItem

if TYPE_CHECKING:
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a concise analyst labeling debate positions.
Given a list of agent opinions, produce exactly one short stance label (5-10 words) \
per agent that captures the semantic core of their position.

Return one line per agent in the format:
agent_id: stance label

Rules:
- Each label must be 5-10 words
- Labels should be human-readable summaries, not quotes
- Similar positions should get identical or near-identical labels
- Do NOT add numbering, bullets, or extra formatting
- Return ONLY the agent_id: label lines, nothing else
"""


# ---------------------------------------------------------------------------
# StanceExtractor
# ---------------------------------------------------------------------------


class StanceExtractor:
    """Extracts semantic stance labels from agent opinions via LLM.

    Follows the pipeline agent pattern (MEM035/MEM041): constructs a synthetic
    WorkItem with agent_id='stance_extractor', calls provider.generate(), and
    parses the response leniently.

    On any failure (provider error, parse error), returns an empty dict and
    logs at WARNING level — this is a graceful fallback, not a hard error.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    async def extract(
        self, opinions: dict[str, Opinion], round_number: int
    ) -> dict[str, str]:
        """Extract semantic stance labels for each agent's opinion.

        Args:
            opinions: Mapping of agent_id -> Opinion.
            round_number: Current simulation round (for observability).

        Returns:
            Dict mapping agent_id -> stance label (5-10 words).
            Returns empty dict on any failure.
        """
        if not opinions:
            return {}

        try:
            context = self._build_context(opinions)
            work_item = WorkItem(
                id=f"stance-extract-r{round_number}",
                agent_id="stance_extractor",
                round_number=round_number,
                task_type="key",
                payload={"agent_count": len(opinions)},
            )
            task = AgentTask(
                work_item=work_item,
                context=context,
                system_prompt=_SYSTEM_PROMPT,
            )

            response = await self._provider.generate(task)
            labels = self._parse_response(response.content, set(opinions.keys()))

            if not labels:
                logger.warning(
                    "Stance extraction produced no valid labels "
                    "(round_number=%d, agent_count=%d)",
                    round_number,
                    len(opinions),
                )
                return {}

            logger.debug(
                "Stance extraction succeeded: %d/%d labels (round_number=%d)",
                len(labels),
                len(opinions),
                round_number,
            )
            return labels

        except Exception:
            logger.warning(
                "Stance extraction failed (round_number=%d)",
                round_number,
                exc_info=True,
            )
            return {}

    def _build_context(self, opinions: dict[str, Opinion]) -> str:
        """Build the batched prompt listing all agent positions."""
        lines = ["Label each agent's position in 5-10 words:\n"]
        for agent_id, opinion in opinions.items():
            lines.append(f"{agent_id}: {opinion.position}")
        return "\n".join(lines)

    @staticmethod
    def _parse_response(
        content: str, valid_agent_ids: set[str]
    ) -> dict[str, str]:
        """Parse LLM response into agent_id -> label mapping.

        Lenient parsing:
        - Splits on first colon
        - Strips whitespace
        - Skips lines that don't match an expected agent_id
        - Skips labels outside 5-10 word range
        """
        labels: dict[str, str] = {}

        for line in content.strip().splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue

            # Split on first colon only
            colon_idx = line.index(":")
            agent_id = line[:colon_idx].strip()
            label = line[colon_idx + 1:].strip()

            # Strip any leading/trailing quotes
            if label.startswith('"') and label.endswith('"'):
                label = label[1:-1].strip()
            if label.startswith("'") and label.endswith("'"):
                label = label[1:-1].strip()

            # Validate agent_id exists in our set
            if agent_id not in valid_agent_ids:
                continue

            # Validate label word count (5-10 words)
            word_count = len(label.split())
            if word_count < 5 or word_count > 10:
                continue

            labels[agent_id] = label

        return labels
