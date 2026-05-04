"""Context builder — resolves WorkItems into fully-contextualized AgentTasks.

The ContextBuilder is the implementation of Worker's task_resolver interface:
    Callable[[WorkItem], Awaitable[AgentTask]]

It captures persona_registry, world_state, and optional memory_provider via
instance state, then builds appropriate prompts for key (individual) and
crowd (batch) task types.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.memory.provider import QuoteProvider
from mirrorfish.models import AgentPersona, AgentTask, WorkItem

logger = logging.getLogger(__name__)

# Type alias for optional memory provider
MemoryProvider = Callable[[str, int], Awaitable[str]] | None


class ContextBuilder:
    """Builds AgentTasks from WorkItems by assembling context and prompts.

    Captures simulation-wide state (personas, world state, key agents) and
    produces a fresh AgentTask for each WorkItem — matching the stateless
    task_resolver contract.

    Args:
        persona_registry: Mapping of agent_id → AgentPersona.
        world_state: Current world/topic state description.
        key_agent_ids: Explicit list of key agent IDs.
        all_agent_ids: All agent IDs in the simulation.
        memory_provider: Optional async callable(agent_id, round_number) → str.
        relationship_graph: Optional RelationshipGraph for graph-aware targeting.
        quote_provider: Optional async callable(agent_id, round_number, targets) → str.
        camp_assignments: Optional mapping of agent_id → camp label ('pro', 'anti', 'neutral').
        tension_instruction: Optional universal tension instruction text for all agents.
    """

    def __init__(
        self,
        persona_registry: dict[str, AgentPersona],
        world_state: str,
        key_agent_ids: list[str],
        all_agent_ids: list[str],
        memory_provider: MemoryProvider = None,
        relationship_graph=None,
        quote_provider: QuoteProvider = None,
        camp_assignments: dict[str, str] | None = None,
        tension_instruction: str | None = None,
    ) -> None:
        self._persona_registry = persona_registry
        self._world_state = world_state
        self._key_agent_ids = key_agent_ids
        self._all_agent_ids = all_agent_ids
        self._memory_provider = memory_provider
        self._relationship_graph = relationship_graph
        self._quote_provider = quote_provider
        self._camp_assignments = camp_assignments or {}
        self._tension_instruction = tension_instruction or ""

    async def build_task(self, work_item: WorkItem) -> AgentTask:
        """Resolve a WorkItem into a fully-contextualized AgentTask.

        For key agents: builds individual prompt with persona, targets, memory.
        For crowd agents: builds batch prompt for all agents in the batch.

        This method signature matches Worker's task_resolver:
            Callable[[WorkItem], Awaitable[AgentTask]]
        """
        if work_item.task_type == "key":
            return await self._build_key_task(work_item)
        else:
            return await self._build_crowd_task(work_item)

    # ------------------------------------------------------------------
    # Key agent task building
    # ------------------------------------------------------------------

    async def _build_key_task(self, work_item: WorkItem) -> AgentTask:
        """Build an individual task for a key agent."""
        agent_id = work_item.agent_id
        persona = self._persona_registry.get(agent_id)

        if persona is None:
            logger.warning(
                "No persona found for key agent %s, using minimal context",
                agent_id,
            )
            persona = AgentPersona(
                id=agent_id,
                name=agent_id,
                role="participant",
                background="Unknown background",
                traits=[],
            )

        # Determine interaction targets (graph-aware when available)
        targets = determine_interaction_targets(
            agent_id=agent_id,
            all_agent_ids=self._all_agent_ids,
            round_number=work_item.round_number,
            agent_type="key",
            relationship_graph=self._relationship_graph,
            key_agent_ids=self._key_agent_ids,
        )

        # Get memory if provider available
        memory = ""
        if self._memory_provider is not None:
            memory = await self._memory_provider(agent_id, work_item.round_number)

        # Get cross-agent quotes if provider available
        quotes = ""
        if self._quote_provider is not None:
            quotes = await self._quote_provider(
                agent_id, work_item.round_number, targets
            )

        # Build context
        context = self._format_key_context(
            persona=persona,
            targets=targets,
            round_number=work_item.round_number,
            memory=memory,
            quotes=quotes,
        )

        # Build system prompt
        system_prompt = self._format_key_system_prompt(persona)

        return AgentTask(
            work_item=work_item,
            context=context,
            system_prompt=system_prompt,
        )

    def _format_key_system_prompt(self, persona: AgentPersona) -> str:
        """Build system prompt for an individual key agent."""
        traits_str = ", ".join(persona.traits) if persona.traits else "none specified"
        parts = [
            f"You are {persona.name}, a {persona.role}.",
            f"Background: {persona.background}",
            f"Traits: {traits_str}",
        ]
        if persona.initial_stance:
            parts.append(f"Your starting position: {persona.initial_stance}")
        if persona.biases:
            parts.append(f"Your known biases: {persona.biases}")
        if persona.influence_factors:
            parts.append(f"What would change your mind: {persona.influence_factors}")

        # Inject camp-specific instruction if agent has a camp assignment
        camp = self._camp_assignments.get(persona.id)
        if camp:
            from mirrorfish.engine.adversarial import get_camp_instruction

            camp_text = get_camp_instruction(camp)
            if camp_text:
                parts.append("")
                parts.append(camp_text)

        # Inject universal tension instruction for all agents
        if self._tension_instruction:
            parts.append("")
            parts.append(self._tension_instruction)

        parts.append("")
        parts.append(
            "Respond with your HONEST opinion on the topic, staying in character. "
            "Use exactly these sections:\n"
            "OPINION: your position (2-3 sentences, specific and substantive)\n"
            "CONFIDENCE: a number 0.0-1.0\n"
            "REASONING: your reasoning (3-5 sentences explaining WHY, with specific examples)\n"
            "INFLUENCES: comma-separated agent IDs that influenced you this round\n"
            "SPEECH: what you say publicly to other agents (1-2 sentences, conversational)"
        )
        return "\n".join(parts)

    def _format_key_context(
        self,
        persona: AgentPersona,
        targets: list[str],
        round_number: int,
        memory: str,
        quotes: str = "",
    ) -> str:
        """Build context block for a key agent task."""
        parts = [
            f"Round {round_number}",
            f"\n## World State\n{self._world_state}",
            f"\n## Your Interactions\nYou are interacting with: {', '.join(targets) if targets else 'no one this round'}",
        ]

        if persona.initial_opinion:
            parts.append(
                f"\n## Your Starting Position\n"
                f"Position: {persona.initial_opinion.position}\n"
                f"Confidence: {persona.initial_opinion.confidence}"
            )

        if memory:
            parts.append(f"\n## Your Memory\n{memory}")

        if quotes:
            parts.append(f"\n{quotes}")

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Crowd agent task building
    # ------------------------------------------------------------------

    async def _build_crowd_task(self, work_item: WorkItem) -> AgentTask:
        """Build a batch task for crowd agents."""
        agent_ids: list[str] = work_item.payload.get("agent_ids", [])

        if not agent_ids:
            logger.warning(
                "Crowd work_item %s has empty agent_ids in payload",
                work_item.id,
            )

        # Get cross-agent quotes from key agents for crowd context
        quotes = ""
        if self._quote_provider is not None:
            # Use first 2 key agent IDs as targets — gives crowd a window
            # into key agent disagreements
            key_targets = self._key_agent_ids[:2]
            if key_targets:
                quotes = await self._quote_provider(
                    agent_ids[0] if agent_ids else "crowd",
                    work_item.round_number,
                    key_targets,
                )

        # Build context describing the batch
        context = self._format_crowd_context(
            agent_ids=agent_ids,
            round_number=work_item.round_number,
            quotes=quotes,
        )

        # Build system prompt for batch processing
        system_prompt = self._format_crowd_system_prompt(agent_ids)

        return AgentTask(
            work_item=work_item,
            context=context,
            system_prompt=system_prompt,
        )

    def _format_crowd_system_prompt(self, agent_ids: list[str]) -> str:
        """Build system prompt for a crowd batch."""
        # Gather archetype info for the batch
        archetypes: list[str] = []
        for aid in agent_ids:
            persona = self._persona_registry.get(aid)
            if persona:
                entry = f"- {aid}: {persona.name} — {persona.background[:200]}"
                if persona.initial_stance:
                    entry += f"\n  Stance: {persona.initial_stance}"
                archetypes.append(entry)
            else:
                archetypes.append(f"- {aid}: general participant")

        archetype_block = "\n".join(archetypes) if archetypes else "- general participants"

        # Build base prompt
        prompt_parts = [
            "You are simulating multiple crowd agents in a single batch.",
            "Each agent is a DISTINCT individual with their own background and perspective.",
            "",
            f"Agents in this batch:\n{archetype_block}",
        ]

        # Inject universal tension instruction for all agents
        if self._tension_instruction:
            prompt_parts.append("")
            prompt_parts.append(self._tension_instruction)

        prompt_parts.append("")
        prompt_parts.append(
            "For EACH agent, produce a response block starting with AGENT:{agent_id}\n"
            "followed by these sections:\n"
            "OPINION: their specific position (2-3 sentences, reflecting their background)\n"
            "CONFIDENCE: a number 0.0-1.0\n"
            "REASONING: brief reasoning from their perspective (2-3 sentences)\n"
            "INFLUENCES: comma-separated agent IDs that influenced them\n"
            "SPEECH: what they say publicly (1 sentence, in their voice)\n\n"
            "Important: Each agent should sound DIFFERENT. Their backgrounds shape their views.\n"
            "Produce one block per agent listed above."
        )

        return "\n".join(prompt_parts)

    def _format_crowd_context(
        self,
        agent_ids: list[str],
        round_number: int,
        quotes: str = "",
    ) -> str:
        """Build context block for a crowd batch task."""
        # For crowd agents, show their key-agent interaction targets
        target_info: list[str] = []
        for aid in agent_ids:
            targets = determine_interaction_targets(
                agent_id=aid,
                all_agent_ids=self._all_agent_ids,
                round_number=round_number,
                agent_type="crowd",
                relationship_graph=self._relationship_graph,
                key_agent_ids=self._key_agent_ids,
            )
            target_info.append(f"- {aid} observes: {', '.join(targets)}")

        targets_block = "\n".join(target_info) if target_info else "- no observations"

        parts = [
            f"Round {round_number}",
            f"\n## World State\n{self._world_state}",
            f"\n## Agent Observations\n{targets_block}",
        ]

        if quotes:
            parts.append(f"\n{quotes}")

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Event injection
    # ------------------------------------------------------------------

    def inject_event(self, text: str) -> None:
        """Append a breaking event to world state for subsequent rounds."""
        self._world_state += f"\n\n## Breaking Event\n{text}"

    # ------------------------------------------------------------------
    # Convenience: as task_resolver callable
    # ------------------------------------------------------------------

    def as_task_resolver(self) -> Callable[[WorkItem], Awaitable[AgentTask]]:
        """Return a bound reference suitable for Worker's task_resolver param.

        Usage:
            builder = ContextBuilder(...)
            worker = Worker(..., task_resolver=builder.as_task_resolver(), ...)
        """
        return self.build_task
