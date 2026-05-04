"""Deterministic routing layer with trust boundary enforcement.

This module is the CRITICAL TRUST BOUNDARY of the v2 engine. All functions
are pure Python (no LLM) so correctness is mechanically provable:

- ``route_private_messages()`` — delivers private messages ONLY to allies
- ``build_public_pool()`` — collects public statements, excluding SILENT agents
- ``build_feed_input()`` — assembles per-agent authorized data (no beliefs,
  no non-ally privates, no reasoning)
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mirrorfish.engine.graph import RelationshipGraphV2
from mirrorfish.models_v2 import AgentOutput, AuthorityState, PrivateMessage


class FeedInput(BaseModel):
    """Authorized information delivered to an agent for a round.

    Contains ONLY data the agent is permitted to see:
    - Public statements from non-SILENT agents
    - Private messages from verified allies
    - Authority context (public knowledge)

    NEVER contains: other agents' beliefs, reasoning, or non-ally private messages.
    """

    agent_id: str
    public_items: list[dict] = Field(default_factory=list)
    private_messages: list[PrivateMessage] = Field(default_factory=list)
    authority_context: dict[str, float] = Field(default_factory=dict)


def route_private_messages(
    outputs: dict[str, AgentOutput],
    graph: RelationshipGraphV2,
) -> dict[str, list[PrivateMessage]]:
    """Route private messages, enforcing ally-only trust boundary.

    A message from sender to recipient is delivered ONLY if the recipient
    is in ``graph.get_allies(sender)``. Messages to non-allies are silently
    dropped — no error is raised, no trace is left.

    Args:
        outputs: Mapping of agent_id → AgentOutput for the round.
        graph: The relationship graph encoding trust relationships.

    Returns:
        Mapping of recipient_id → list of PrivateMessages addressed to them.
        Only contains entries for agents who actually received messages.
    """
    routed: dict[str, list[PrivateMessage]] = {}

    for sender_id, output in sorted(outputs.items()):
        allies = graph.get_allies(sender_id)
        for msg in output.private_messages:
            # TRUST BOUNDARY: only deliver to allies
            if msg.recipient_id not in allies:
                continue
            routed.setdefault(msg.recipient_id, []).append(msg)

    return routed


def build_public_pool(
    outputs: dict[str, AgentOutput],
) -> dict[str, str]:
    """Build the public statement pool, excluding SILENT agents.

    Agents whose action type is ``SILENT`` are excluded — their public
    statement is not visible to anyone this round.

    Args:
        outputs: Mapping of agent_id → AgentOutput for the round.

    Returns:
        Mapping of agent_id → public_statement text for non-SILENT agents.
    """
    pool: dict[str, str] = {}

    for agent_id, output in sorted(outputs.items()):
        if output.action.type == "SILENT":
            continue
        pool[agent_id] = output.public_statement

    return pool


def build_feed_input(
    agent_id: str,
    graph: RelationshipGraphV2,
    public_pool: dict[str, str],
    routed_privates: dict[str, list[PrivateMessage]],
    authority_states: dict[str, AuthorityState],
) -> FeedInput:
    """Assemble authorized feed input for a single agent.

    CRITICAL TRUST GUARANTEES:
    - ``public_items`` contains only statements from the public pool
      (SILENT agents already excluded by ``build_public_pool``)
    - ``private_messages`` contains only messages already routed to this
      agent (ally-only filtering done by ``route_private_messages``)
    - ``authority_context`` is public knowledge (everyone sees everyone's authority)
    - NO agent's ``belief`` or ``reasoning`` ever appears here

    Args:
        agent_id: The agent receiving this feed input.
        graph: Relationship graph (unused directly here but available for
            future extensions like attention filtering).
        public_pool: Output of ``build_public_pool()``.
        routed_privates: Output of ``route_private_messages()``.
        authority_states: Current authority states for all agents.

    Returns:
        A ``FeedInput`` containing only authorized data for this agent.
    """
    # Public items: all non-SILENT statements (already filtered by build_public_pool)
    public_items = [
        {"source_agent_id": source_id, "content": content}
        for source_id, content in sorted(public_pool.items())
    ]

    # Private messages: only those routed TO this agent (trust already enforced)
    private_messages = routed_privates.get(agent_id, [])

    # Authority context: public knowledge — all agents' effective authority
    authority_context = {
        aid: state.credibility.effective_authority
        for aid, state in sorted(authority_states.items())
    }

    return FeedInput(
        agent_id=agent_id,
        public_items=public_items,
        private_messages=private_messages,
        authority_context=authority_context,
    )
