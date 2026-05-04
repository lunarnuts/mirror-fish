"""Action categorization for per-round agent outputs.

Processes a round's agent outputs into structured ActionEffects, categorizing
amplifications, counters, coalition signals, reframes, and silent agents.
This is a pure categorization module — no state, no config dependencies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from mirrorfish.models_v2 import AgentAction, AgentOutput

logger = logging.getLogger(__name__)


@dataclass
class ActionEffects:
    """Structured effects derived from a round's agent actions.

    Fields:
        amplifications: target_id → list of agent_ids who amplified them
        counters: target_id → list of agent_ids who countered them
        coalition_signals: target_id → list of agent_ids signaling coalition
        reframes: agent_id → reframe_text they produced
        silent_agents: list of agent_ids who chose SILENT
    """

    amplifications: dict[str, list[str]] = field(default_factory=dict)
    counters: dict[str, list[str]] = field(default_factory=dict)
    coalition_signals: dict[str, list[str]] = field(default_factory=dict)
    reframes: dict[str, str] = field(default_factory=dict)
    silent_agents: list[str] = field(default_factory=list)


class ActionProcessor:
    """Categorizes all agents' actions from a round into structured effects.

    Iterates over a dict[str, AgentOutput] and populates ActionEffects.
    Self-targeting actions are ignored. Missing target_agent_id on targeted
    actions (AMPLIFY, COUNTER, COALITION) causes the action to be skipped.
    """

    @staticmethod
    def process_round_actions(outputs: dict[str, AgentOutput]) -> ActionEffects:
        """Process all agent outputs for a round into categorized effects.

        Args:
            outputs: Mapping of agent_id → AgentOutput for the round.

        Returns:
            ActionEffects with all actions categorized.
        """
        effects = ActionEffects()

        if not outputs:
            return effects

        for agent_id, output in outputs.items():
            action: AgentAction = output.action
            action_type = action.type

            if action_type == "SILENT":
                effects.silent_agents.append(agent_id)
                logger.debug("Agent %s chose SILENT", agent_id)
                continue

            if action_type == "POST":
                # POST is a self-action (publishing), no target categorization
                continue

            if action_type == "REFRAME":
                # REFRAME stores the agent's reframe text
                reframe_text = action.reframe_text or ""
                effects.reframes[agent_id] = reframe_text
                logger.debug("Agent %s produced REFRAME", agent_id)
                continue

            # Targeted actions: AMPLIFY, COUNTER, COALITION
            target_id = action.target_agent_id
            if not target_id:
                logger.debug(
                    "Agent %s action %s missing target_agent_id, skipping",
                    agent_id,
                    action_type,
                )
                continue

            # Skip self-targeting
            if target_id == agent_id:
                logger.debug(
                    "Agent %s self-targeted with %s, skipping",
                    agent_id,
                    action_type,
                )
                continue

            if action_type == "AMPLIFY":
                effects.amplifications.setdefault(target_id, []).append(agent_id)
                logger.debug("Agent %s amplified %s", agent_id, target_id)
            elif action_type == "COUNTER":
                effects.counters.setdefault(target_id, []).append(agent_id)
                logger.debug("Agent %s countered %s", agent_id, target_id)
            elif action_type == "COALITION":
                effects.coalition_signals.setdefault(target_id, []).append(agent_id)
                logger.debug(
                    "Agent %s signaled coalition toward %s", agent_id, target_id
                )

        return effects
