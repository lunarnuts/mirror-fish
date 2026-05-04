"""Feed curation agent — LLM-based for key agents, rule-based for crowd.

FeedAgent generates per-agent curated feeds that maintain belief isolation:
each agent sees only information they are authorized to see, framed through
their own perspective.

Follows the pipeline agent pattern (MEM035/MEM098): synthetic WorkItem with
agent_id='feed_agent', load_prompt('feed_agent', 'system'), fail-safe returns
on any exception.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from mirrorfish.models import AgentTask, WorkItem
from mirrorfish.models_v2 import AgentFeed, AuthorityState, FeedItem
from mirrorfish.prompts import load_prompt
from mirrorfish.providers.base import ProviderError

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.engine.routing import FeedInput
    from mirrorfish.models import AgentPersona
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class FeedAgent:
    """Generates curated information feeds for agents.

    Two modes:
    - ``generate_feed()`` — LLM-based curation for key agents. Builds a prompt
      from the authorized FeedInput and the agent's persona, sends to the LLM,
      and parses the structured JSON response into an AgentFeed.
    - ``generate_crowd_feed()`` — Rule-based curation for crowd agents. Sorts
      public items by authority weight and concatenates top N as plain text.

    On ANY failure in generate_feed(), logs WARNING and returns a fallback
    AgentFeed constructed directly from the raw public items — ensuring
    downstream consumers always receive valid data.
    """

    def __init__(self, provider: LLMProvider, config: SimulationConfig) -> None:
        """Initialize FeedAgent.

        Args:
            provider: LLM provider for generating curated feeds.
            config: Simulation configuration (provides feed_attention_budget).
        """
        self._provider = provider
        self._config = config

    async def generate_feed(
        self,
        feed_input: FeedInput,
        persona: AgentPersona,
        config: SimulationConfig,
    ) -> AgentFeed:
        """Generate a curated feed for a key agent via LLM.

        Constructs a synthetic WorkItem (pipeline agent pattern), builds context
        from the authorized FeedInput fields, calls the LLM provider, and parses
        the JSON response into an AgentFeed.

        On any failure (ProviderError, JSON parse error, validation error), logs
        WARNING and returns a fallback AgentFeed built from raw public_items.

        Args:
            feed_input: Authorized information for this agent.
            persona: The agent's persona (identity, role, traits).
            config: Simulation config (attention budget, etc.).

        Returns:
            AgentFeed with curated items, or fallback on error.
        """
        agent_id = feed_input.agent_id
        try:
            # Build synthetic WorkItem (pipeline agent pattern)
            work_item = WorkItem(
                id=f"feed-gen-{agent_id}",
                agent_id="feed_agent",
                round_number=0,
                task_type="key",
                payload={"target_agent_id": agent_id},
            )

            # Build context from FeedInput fields
            context = self._build_context(feed_input, persona, config)

            # Build AgentTask with system prompt
            task = AgentTask(
                work_item=work_item,
                context=context,
                system_prompt=load_prompt("feed_agent", "system"),
            )

            # Call LLM
            response = await self._provider.generate(task)
            content = response.content.strip()

            # Strip markdown fences if present
            if content.startswith("```"):
                lines = content.split("\n")
                # Remove first and last fence lines
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                content = "\n".join(lines)

            # Parse JSON response
            data = json.loads(content)

            # Validate into FeedItem objects
            items = []
            for item_data in data.get("items", []):
                items.append(FeedItem(
                    source_agent_id=item_data["source_agent_id"],
                    content=item_data["content"],
                    item_type=item_data.get("item_type", "post"),
                    round_number=item_data.get("round_number", 0),
                    authority_weight=item_data.get("authority_weight", 0.5),
                ))

            summary = data.get("summary", "")

            return AgentFeed(
                agent_id=agent_id,
                items=items,
                summary=summary,
            )

        except (ProviderError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "Feed generation failed for agent_id=%s: %s",
                agent_id,
                exc,
                exc_info=True,
            )
            return self._build_fallback_feed(feed_input)

        except Exception as exc:
            logger.warning(
                "Feed generation failed unexpectedly for agent_id=%s: %s",
                agent_id,
                exc,
                exc_info=True,
            )
            return self._build_fallback_feed(feed_input)

    def generate_crowd_feed(
        self,
        public_pool: dict[str, str],
        authority_states: dict[str, AuthorityState],
        config: SimulationConfig,
    ) -> str:
        """Generate a rule-based feed for crowd agents (no LLM).

        Sorts public_pool items by their authority weight descending, takes
        top N items (N = config.feed_attention_budget), and concatenates as
        plain text.

        Args:
            public_pool: Mapping of agent_id → public statement text.
            authority_states: Current authority states for all agents.
            config: Simulation config (provides feed_attention_budget).

        Returns:
            Plain text feed string with agent statements and authority scores.
        """
        # Build list of (authority_weight, agent_id, statement)
        weighted_items: list[tuple[float, str, str]] = []
        for agent_id, statement in public_pool.items():
            authority = 0.5  # default if agent not in authority_states
            if agent_id in authority_states:
                authority = authority_states[agent_id].credibility.effective_authority
            weighted_items.append((authority, agent_id, statement))

        # Sort by authority descending, then agent_id for determinism
        weighted_items.sort(key=lambda x: (-x[0], x[1]))

        # Take top N items
        budget = config.feed_attention_budget
        top_items = weighted_items[:budget]

        # Format as plain text
        lines = []
        for authority, agent_id, statement in top_items:
            lines.append(f"[{agent_id} (authority: {authority:.1f})]: {statement}")

        return "\n".join(lines)

    def _build_context(
        self,
        feed_input: FeedInput,
        persona: AgentPersona,
        config: SimulationConfig,
    ) -> str:
        """Build the LLM context string from FeedInput and persona."""
        parts: list[str] = []

        # Agent identity
        parts.append(f"Agent: {persona.name} ({persona.role})")
        parts.append(f"Background: {persona.background}")
        parts.append(f"Traits: {', '.join(persona.traits)}")
        parts.append(f"Attention budget: {config.feed_attention_budget}")
        parts.append("")

        # Public items
        parts.append("=== PUBLIC STATEMENTS ===")
        for item in feed_input.public_items:
            source = item.get("source_agent_id", "unknown")
            content = item.get("content", "")
            authority = feed_input.authority_context.get(source, 0.5)
            parts.append(f"[{source} (authority: {authority:.2f})]: {content}")
        parts.append("")

        # Private messages (if any)
        if feed_input.private_messages:
            parts.append("=== PRIVATE MESSAGES (from allies) ===")
            for msg in feed_input.private_messages:
                parts.append(f"[From ally]: {msg.content}")
            parts.append("")

        # Authority context
        parts.append("=== AUTHORITY SCORES ===")
        for agent_id, score in sorted(feed_input.authority_context.items()):
            parts.append(f"  {agent_id}: {score:.2f}")

        return "\n".join(parts)

    def _build_fallback_feed(self, feed_input: FeedInput) -> AgentFeed:
        """Build a fallback AgentFeed from raw public items on failure.

        Creates one FeedItem per public_item with item_type='post' and
        authority_weight sourced from authority_context.
        """
        items: list[FeedItem] = []
        for pub_item in feed_input.public_items:
            source_id = pub_item.get("source_agent_id", "unknown")
            content = pub_item.get("content", "")
            authority = feed_input.authority_context.get(source_id, 0.5)
            items.append(FeedItem(
                source_agent_id=source_id,
                content=content,
                item_type="post",
                round_number=0,
                authority_weight=authority,
            ))

        return AgentFeed(
            agent_id=feed_input.agent_id,
            items=items,
            summary="Fallback feed — LLM curation unavailable.",
        )
