# Mirrorfish v2: Complete Architecture Specification

> **Purpose:** Implementation-ready architecture for an AI coding agent to build from.
> All design decisions are finalized. Ambiguities are resolved. Build this.

---

## 1. System Overview

Mirrorfish v2 is a **strategic opinion simulation engine** for market research. It models how stakeholders with competing material interests shape public discourse, form coalitions, and arrive at (or fail to arrive at) consensus — through strategic communication rather than honest polling.

### Core Loop

```
SEED → RESEARCH → PERSONAS → [ROUND 1..N] → ANALYSIS REPORT

Each round:
  1. Feed Generation (per key agent, isolated LLM calls)
  2. Agent Execution (per key agent + batched crowd, isolated LLM calls)  
  3. Routing (deterministic, no LLM)
  4. Metrics Update (deterministic, no LLM)
  5. Stop Check (convergence / equilibrium / round cap)
```

### What Changes from v1

| Component | v1 (Current) | v2 (This Spec) |
|---|---|---|
| Agent output | Single opinion | Belief + Public + Private + Action |
| Agent context | Shared seed data | Per-agent tailored feed |
| Interaction | Random | Relationship-graph-driven |
| Interests | None | Material interests with utility functions |
| Information flow | None (isolated polling) | Feed Agent with graph-aware routing |
| Convergence | Public position clustering | Multi-metric (belief, public, gap, coalitions) |
| Memory | Built but unused | Integrated via feed history |
| Actions | None | AMPLIFY, COUNTER, COALITION, REFRAME, SILENT, POST |

---

## 2. Directory Structure

```
mirrorfish/
├── models.py                    # MODIFY — add new domain models
├── config.py                    # MODIFY — add v2 config options
├── cli.py                       # MODIFY — add v2 commands
│
├── pipeline/                    # KEEP — seed, research, persona generation
│   ├── orchestrator.py          # MODIFY — wire v2 simulation loop
│   ├── persona_gen.py           # MODIFY — generate interests + cognitive profiles
│   ├── seed_agent.py            # KEEP AS-IS
│   ├── research_agent.py        # KEEP AS-IS
│   └── ...
│
├── engine/                      # MAJOR CHANGES
│   ├── round_controller.py      # REWRITE — new round loop with feed + routing
│   ├── context_builder.py       # REWRITE — belief/public/private prompt construction
│   ├── output_parser.py         # REWRITE — parse 4-section output
│   ├── interaction.py           # DELETE — replaced by feed agent + routing
│   ├── convergence.py           # REWRITE — multi-metric convergence
│   ├── feed_agent.py            # NEW — per-agent feed generation
│   ├── routing.py               # NEW — deterministic message routing
│   ├── authority.py             # NEW — authority + credibility scoring
│   ├── actions.py               # NEW — action processing and effects
│   ├── overton.py               # NEW — overton window tracking
│   ├── metrics.py               # NEW — per-round simulation metrics
│   ├── events.py                # NEW — mid-simulation event injection
│   ├── pool.py                  # KEEP — worker pool (async execution)
│   ├── queue.py                 # KEEP — priority queue
│   ├── worker.py                # KEEP — stateless task execution
│   └── stop_signal.py           # MODIFY — new stop conditions
│
├── memory/                      # KEEP — used for feed history persistence
│   ├── store.py
│   ├── sliding_window.py
│   └── schemas.py
│
├── providers/                   # KEEP AS-IS
│   ├── base.py
│   ├── claude.py
│   ├── openai.py
│   └── mock.py
│
├── report/                      # MODIFY — new analysis dimensions
│   ├── report_agent.py
│   ├── html_generator.py
│   └── schemas.py
│
└── lifecycle/                   # KEEP AS-IS
    ├── daemon.py
    ├── checkpoint.py
    ├── cost_estimator.py
    ├── dry_run.py
    └── stream.py
```

---

## 3. Domain Models (`models.py`)

### 3.1 Core Types

```python
"""Core domain models for mirrorfish v2 simulations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Agent Identity & Configuration
# ---------------------------------------------------------------------------

class AgentInterests(BaseModel):
    """What outcome this agent wants and why — drives strategic behavior."""
    desired_outcome: str          # What consensus they want to emerge
    payoff: str                   # Why that outcome benefits them materially
    threat: str                   # What outcome would harm them
    strategic_style: Literal[
        "aggressive_advocate",    # Loud, direct, high-volume posting
        "subtle_influencer",      # Works through framing and private channels
        "coalition_builder",      # Focuses on alliances and amplification
        "contrarian_disruptor",   # Attacks dominant narratives
        "authoritative_framer",   # Uses expertise/status to define terms
    ]


class CognitiveProfile(BaseModel):
    """Psychological parameters governing how the agent processes information."""
    attention_budget: int = 3             # Max items deeply processed per round (2-5)
    motivated_reasoning: float = 0.5      # 0.0=rational, 1.0=fully interest-driven belief updates
    identity_threat_sensitivity: float = 0.5  # Rejects identity-threatening info
    emotional_susceptibility: float = 0.3     # Emotional content bypasses rational processing
    commitment_escalation: float = 0.4        # Public positions lock in beliefs over time
    switch_threshold: float = 0.6             # Granovetter threshold — % of group before switching
    loss_aversion: float = 2.5                # Threats weighted Nx vs opportunities


class AgentPersona(BaseModel):
    """Full agent identity — static for the simulation duration."""
    id: str
    name: str
    role: str
    background: str
    traits: list[str]
    interests: AgentInterests
    cognitive_profile: CognitiveProfile = Field(default_factory=CognitiveProfile)
    initial_stance: str | None = None
    biases: str | None = None
    influence_factors: str | None = None
    authority_base: float = 0.5           # Starting authority (0.0-1.0)
    trust_tier: Literal["inner_circle", "ally", "acquaintance"] = "acquaintance"


# ---------------------------------------------------------------------------
# Round Outputs (per agent, per round)
# ---------------------------------------------------------------------------

class AgentOutput(BaseModel):
    """Complete output from an agent for a single round."""
    agent_id: str
    round_number: int
    belief: str                    # Internal — never shared with other agents
    public_statement: str          # Broadcast to all via Feed Agent
    private_statement: str | None  # Routed to allies only; None = nothing to say
    confidence: float              # On the public position (how hard they're pushing)
    reasoning: str                 # Why this public position serves their interests
    action: AgentAction


class AgentAction(BaseModel):
    """Strategic action taken this round."""
    type: Literal["POST", "AMPLIFY", "COUNTER", "COALITION", "REFRAME", "SILENT"]
    target_agent_id: str | None = None  # Required for AMPLIFY, COUNTER, COALITION, REFRAME
    reframe_text: str | None = None     # Required for REFRAME — how they reinterpret the target's statement


# ---------------------------------------------------------------------------
# Feed & Routing
# ---------------------------------------------------------------------------

class FeedItem(BaseModel):
    """A single item in an agent's tailored feed."""
    source_agent_id: str
    content: str                   # The public statement
    relationship_type: str         # How this source relates to the recipient
    authority_score: float         # Source's current authority
    framing: str                   # How feed agent framed this (urgent/supportive/rival/etc.)


class AgentFeed(BaseModel):
    """The complete feed digest delivered to an agent for a round."""
    recipient_agent_id: str
    round_number: int
    digest: str                    # LLM-generated summary (what they "see")
    private_messages: list[PrivateMessage] = []


class PrivateMessage(BaseModel):
    """A private message routed mechanically from ally to ally."""
    from_agent_id: str
    content: str
    round_number: int


# ---------------------------------------------------------------------------
# Authority & Credibility
# ---------------------------------------------------------------------------

class CredibilityScore(BaseModel):
    """Dynamic credibility state for an agent."""
    score: float = 0.5            # Current credibility (0.0-1.0)
    consistency: float = 1.0      # How stable public positions have been
    coalition_support: float = 0.0  # Fraction of agents amplifying them
    challenges_unanswered: int = 0  # Times they were countered without responding


class AuthorityState(BaseModel):
    """Combined authority + credibility for an agent."""
    agent_id: str
    base_authority: float          # From role (static)
    credibility: CredibilityScore  # Dynamic
    effective_authority: float     # base * credibility.score (computed)


# ---------------------------------------------------------------------------
# Simulation State
# ---------------------------------------------------------------------------

class OvertonWindow(BaseModel):
    """The range of publicly acceptable positions."""
    center_position: str           # The current "mainstream" view
    acceptable_range: float = 0.5  # How far you can deviate (0.0-1.0)
    shift_velocity: float = 0.0    # How fast the window is moving
    shift_direction: str = "stable"  # Which way: "toward_disruption", "toward_status_quo", "stable"


class CoalitionState(BaseModel):
    """Detected coalition of aligned agents."""
    id: str
    member_ids: list[str]
    shared_narrative: str          # What this coalition publicly pushes
    stability_rounds: int = 0     # How many consecutive rounds this coalition existed


class RoundMetrics(BaseModel):
    """Simulation-level metrics computed after each round."""
    round_number: int
    belief_convergence: float      # Are agents privately agreeing? (0.0-1.0)
    public_convergence: float      # Are public narratives aligning? (0.0-1.0)
    narrative_gap: float           # Avg distance between belief and public (0.0-1.0)
    coalition_stability: float     # Have alliance patterns stabilized? (0.0-1.0)
    overton_window: OvertonWindow
    coalitions: list[CoalitionState]
    cascade_potential: float       # How close to phase transition (0.0-1.0)
    information_entropy: float     # Diversity of positions remaining (0.0-1.0)
    credibility_gini: float        # Concentration of influence (0.0-1.0)
    action_distribution: dict[str, int]  # Action type → count


class RoundState(BaseModel):
    """Complete state snapshot after a round completes."""
    round_number: int
    outputs: dict[str, AgentOutput]          # agent_id → their full output
    metrics: RoundMetrics
    authority_states: dict[str, AuthorityState]
    event_injected: str | None = None        # If an external event fired this round


class SimulationResult(BaseModel):
    """Final result of a complete simulation run."""
    rounds: list[RoundState]
    stop_reason: Literal[
        "true_convergence",       # Belief + public both converged
        "strategic_equilibrium",  # Positions stable but belief ≠ public (Nash)
        "polarization_lock",      # Two+ coalitions locked in opposition
        "round_cap",              # Hit max rounds
    ]
    final_metrics: RoundMetrics
    belief_trajectory: dict[str, list[str]]    # agent_id → beliefs over time
    public_trajectory: dict[str, list[str]]    # agent_id → public statements over time
    narrative_gap_trajectory: list[float]       # Gap metric per round
```

---

## 4. Configuration (`config.py`)

```python
class SimulationConfig(BaseModel):
    """Top-level configuration for a mirrorfish v2 simulation run."""

    # Provider
    provider: str = "claude"
    model: str = "claude-sonnet-4-20250514"
    feed_model: str = "claude-sonnet-4-20250514"  # Can use cheaper model for feeds

    # Concurrency
    max_concurrency: int = 5

    # Agent counts
    key_agent_count: int = 5
    crowd_agent_count: int = 10
    crowd_batch_size: int = 10

    # Round control
    max_rounds: int = 20
    min_rounds: int = 5               # Must run at least this many before stopping

    # Convergence thresholds
    belief_convergence_threshold: float = 0.7
    public_convergence_threshold: float = 0.7
    equilibrium_stability_rounds: int = 3  # Consecutive stable rounds to declare equilibrium
    polarization_lock_rounds: int = 4      # Consecutive locked rounds to declare deadlock

    # Feed configuration
    feed_attention_budget: int = 3     # Default items per feed (override per agent via CognitiveProfile)
    feed_history_window: int = 3       # How many prior rounds' feeds to retain

    # Authority & credibility
    credibility_decay_rate: float = 0.05    # Per-round decay if not actively posting
    credibility_counter_penalty: float = 0.1  # Penalty for unanswered COUNTER
    credibility_consistency_bonus: float = 0.02  # Per-round bonus for consistent positions
    credibility_amplification_bonus: float = 0.05  # Bonus when others AMPLIFY you

    # Overton window
    overton_shift_rate: float = 0.1   # How fast the window moves per round
    overton_credibility_penalty: float = 0.15  # Penalty for speaking outside window

    # Events
    event_schedule: dict[int, str] = {}  # round_number → event description
    random_event_probability: float = 0.0  # Probability of random event per round

    # Token budget
    token_budget: int = 16000

    # Output
    output_dir: str = "./simulation_output"
    persist_beliefs: bool = True       # Store belief layer (for analysis)
    persist_private: bool = True       # Store private messages (for analysis)
```

---

## 5. Relationship Graph (`engine/graph.py`)

### 5.1 Data Model

```python
"""Relationship graph with typed edges driving feed routing and interaction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


EdgeType = Literal[
    "disrupts",       # Source threatens target
    "enables",        # Source supports/allies with target
    "depends_on",     # Source depends on target
    "competes_with",  # Mutual rivalry
    "influences",     # Source has ideological pull on target
    "employs",        # Source employs target (constrains target's speech)
    "regulates",      # Source regulates target (authority over target)
]


class GraphEdge(BaseModel):
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0    # Strength of relationship


class RelationshipGraph(BaseModel):
    """Directed graph of agent relationships."""
    edges: list[GraphEdge]

    def get_edges_for(self, agent_id: str) -> dict[str, list[GraphEdge]]:
        """Get all edges involving this agent, grouped by relationship role."""
        result = {
            "threats": [],       # Others that disrupt this agent
            "allies": [],        # Mutual enables edges
            "dependencies": [],  # Agents this one depends on
            "rivals": [],        # competes_with (bidirectional)
            "influencers": [],   # Agents that influence this one
            "employers": [],     # Agents that employ/constrain this one
            "regulators": [],    # Agents that regulate this one
            "influenced_by_me": [],  # Agents this one influences
        }
        for edge in self.edges:
            if edge.target_id == agent_id:
                if edge.edge_type == "disrupts":
                    result["threats"].append(edge)
                elif edge.edge_type == "enables":
                    result["allies"].append(edge)
                elif edge.edge_type == "influences":
                    result["influencers"].append(edge)
                elif edge.edge_type == "employs":
                    result["employers"].append(edge)
                elif edge.edge_type == "regulates":
                    result["regulators"].append(edge)
                elif edge.edge_type == "competes_with":
                    result["rivals"].append(edge)
            if edge.source_id == agent_id:
                if edge.edge_type == "enables":
                    result["allies"].append(edge)
                elif edge.edge_type == "depends_on":
                    result["dependencies"].append(edge)
                elif edge.edge_type == "influences":
                    result["influenced_by_me"].append(edge)
                elif edge.edge_type == "competes_with":
                    result["rivals"].append(edge)
        return result

    def get_allies(self, agent_id: str) -> list[str]:
        """Get all allied agent IDs (bidirectional enables edges)."""
        allies = set()
        for edge in self.edges:
            if edge.edge_type == "enables":
                if edge.source_id == agent_id:
                    allies.add(edge.target_id)
                elif edge.target_id == agent_id:
                    allies.add(edge.source_id)
        return list(allies)

    def get_private_message_recipients(self, agent_id: str) -> list[str]:
        """Determine who this agent can send private messages to.
        
        Rule: A can message B if:
          - A enables B, OR
          - B enables A, OR
          - A and B share a mutual enables edge with a third agent
        """
        direct_allies = set(self.get_allies(agent_id))
        # Coalition proximity: allies of allies
        extended = set()
        for ally_id in direct_allies:
            for edge in self.edges:
                if edge.edge_type == "enables":
                    if edge.source_id == ally_id and edge.target_id != agent_id:
                        extended.add(edge.target_id)
                    elif edge.target_id == ally_id and edge.source_id != agent_id:
                        extended.add(edge.source_id)
        return list(direct_allies | extended)
```

---

## 6. Routing Layer (`engine/routing.py`)

```python
"""Deterministic message routing — no LLM involved.

This module IS the trust boundary. It decides what information
each agent is authorized to see. The Feed Agent only receives
what this module provides.
"""

from __future__ import annotations

from mirrorfish.models import AgentOutput, PrivateMessage


def route_private_messages(
    round_outputs: dict[str, AgentOutput],
    graph: RelationshipGraph,
) -> dict[str, list[PrivateMessage]]:
    """Route private statements by graph edges. No LLM. No interpretation.
    
    Returns: dict of recipient_agent_id → list of PrivateMessages they receive.
    """
    messages: dict[str, list[PrivateMessage]] = {}
    
    for agent_id, output in round_outputs.items():
        if not output.private_statement:
            continue
        
        recipients = graph.get_private_message_recipients(agent_id)
        for recipient_id in recipients:
            if recipient_id == agent_id:
                continue
            messages.setdefault(recipient_id, []).append(
                PrivateMessage(
                    from_agent_id=agent_id,
                    content=output.private_statement,
                    round_number=output.round_number,
                )
            )
    
    return messages


def build_public_pool(round_outputs: dict[str, AgentOutput]) -> dict[str, str]:
    """Collect all public statements into the public pool.
    
    Returns: dict of agent_id → public_statement
    """
    return {
        agent_id: output.public_statement
        for agent_id, output in round_outputs.items()
        if output.action.type != "SILENT"  # Silent agents don't enter the pool
    }


def build_feed_input(
    agent_id: str,
    public_pool: dict[str, str],
    private_messages: dict[str, list[PrivateMessage]],
    graph: RelationshipGraph,
    authority_states: dict[str, AuthorityState],
) -> FeedInput:
    """Construct the authorized input for the Feed Agent call.
    
    THIS IS THE TRUST BOUNDARY.
    The Feed Agent sees ONLY what this function provides.
    It never sees: beliefs, non-ally private messages, other agents' feeds.
    """
    edges = graph.get_edges_for(agent_id)
    my_private = private_messages.get(agent_id, [])
    
    return FeedInput(
        recipient_agent_id=agent_id,
        public_pool=public_pool,
        private_messages=my_private,
        relationship_edges=edges,
        authority_states=authority_states,
    )


class FeedInput(BaseModel):
    """Authorized input for a single Feed Agent call. Nothing else enters."""
    recipient_agent_id: str
    public_pool: dict[str, str]
    private_messages: list[PrivateMessage]
    relationship_edges: dict[str, list]  # From graph.get_edges_for()
    authority_states: dict[str, AuthorityState]
```

---

## 7. Feed Agent (`engine/feed_agent.py`)

### 7.1 Responsibilities
- Takes authorized input (public pool + private messages + graph edges + authority)
- Produces a tailored feed digest for one agent
- Frames content according to relationship types
- Does NOT editorialize, infer hidden motivations, or leak information

### 7.2 Prompt Template

```python
FEED_SYSTEM_PROMPT = """You are a news feed algorithm. Your job is to construct a personalized 
information digest for {agent_name} ({agent_role}).

You will receive:
1. Public statements from various agents
2. Private messages from this agent's allies
3. Relationship context (who is a threat, ally, rival, etc.)
4. Authority scores for each agent

RULES:
- Frame content according to relationship type (threats feel urgent, allies feel supportive, etc.)
- Higher-authority agents' statements get more prominent placement
- Agents with no relationship get minimal or no mention
- Do NOT editorialize or infer hidden motivations
- Do NOT add interpretive framing beyond what relationship type implies
- Report WHAT was said, not what it "might mean"
- Include private messages in a separate "Messages from your network" section
- Limit the digest to {attention_budget} main items + private messages

OUTPUT FORMAT:
## Your Feed

### [Urgent/Important/Notable] — {source_agent_name}
{their public statement, framed by relationship type}

### Messages from your network
- From {ally_name}: {private message content}

### Background chatter
{brief 1-line summaries of less relevant agents, if any}
"""


FEED_CONTEXT_TEMPLATE = """## Public Statements This Round

{formatted_public_pool}

## Private Messages For You

{formatted_private_messages}

## Your Relationships
Threats (their success hurts you): {threat_agents}
Allies (mutual support): {ally_agents}
You depend on: {dependency_agents}
Rivals (competing narratives): {rival_agents}
Authorities over you: {authority_agents}
You influence: {influenced_agents}

## Authority Scores
{formatted_authority_scores}
"""
```

### 7.3 Implementation

```python
class FeedAgent:
    """Generates per-agent tailored feeds. One LLM call per key agent."""
    
    def __init__(self, provider: LLMProvider, config: SimulationConfig):
        self._provider = provider
        self._config = config
    
    async def generate_feed(
        self,
        feed_input: FeedInput,
        persona: AgentPersona,
    ) -> AgentFeed:
        """Generate a tailored feed for one agent.
        
        ISOLATION: This method receives ONLY authorized information.
        The trust boundary is in routing.build_feed_input(), not here.
        """
        system_prompt = FEED_SYSTEM_PROMPT.format(
            agent_name=persona.name,
            agent_role=persona.role,
            attention_budget=persona.cognitive_profile.attention_budget,
        )
        
        context = self._format_context(feed_input, persona)
        
        task = AgentTask(
            work_item=WorkItem(
                id=f"feed-{feed_input.recipient_agent_id}-r{round_number}",
                agent_id="feed_agent",
                round_number=round_number,
                task_type="key",
                payload={},
            ),
            context=context,
            system_prompt=system_prompt,
        )
        
        response = await self._provider.generate(task)
        
        return AgentFeed(
            recipient_agent_id=feed_input.recipient_agent_id,
            round_number=round_number,
            digest=response.content,
            private_messages=feed_input.private_messages,
        )
    
    async def generate_crowd_feed(
        self,
        public_pool: dict[str, str],
        authority_states: dict[str, AuthorityState],
        round_number: int,
    ) -> str:
        """Generate a generic public summary for crowd agents (not personalized).
        
        Crowd agents are observers, not strategic actors.
        They get a single shared summary of high-authority public statements.
        """
        # Simple: top 5 statements by authority, no personalization
        sorted_agents = sorted(
            authority_states.items(),
            key=lambda x: x[1].effective_authority,
            reverse=True,
        )[:5]
        
        summary_parts = []
        for agent_id, auth in sorted_agents:
            if agent_id in public_pool:
                summary_parts.append(
                    f"- {agent_id} (authority: {auth.effective_authority:.2f}): "
                    f"{public_pool[agent_id]}"
                )
        
        return "## Public Discourse Summary\n\n" + "\n".join(summary_parts)
```

---

## 8. Agent Execution (`engine/context_builder.py`)

### 8.1 Key Agent System Prompt

```python
KEY_AGENT_SYSTEM_PROMPT = """You are {name}, a {role}.
Background: {background}
Traits: {traits}

## Your Material Interests
You WANT the group consensus to be: {desired_outcome}
Because: {payoff}
You are THREATENED by: {threat}
Your operating style: {strategic_style}

## Your Cognitive Tendencies
- You tend to weight evidence that supports your interests more heavily (motivated reasoning)
- Threats feel {loss_aversion}x more important than opportunities
- Once you've taken a public position, you feel pressure to maintain it (commitment)
- You are sensitive to what your professional identity demands you believe

## Constraints
- Your PUBLIC statement must serve your interests while remaining within your credible range
- Your credibility score is {credibility} — extreme claims will cost you credibility
- The Overton window (range of "acceptable" positions) is currently: {overton_description}
- Positions outside this range will be dismissed by most agents
- You CAN and SHOULD say different things publicly vs. privately vs. what you believe
- You have been {consistency_description} in your public positions so far

## Prior Round History
{action_history_summary}

## Output Format (ALL sections required)

BELIEF: What you actually think is true based on all evidence you've seen (2-3 sentences).
Be honest here — this is your internal assessment. Factor in your biases and motivated reasoning.
Nobody else will see this.

PUBLIC: What you say to the group (2-3 sentences).
This goes on the public feed. It should serve your interests while staying within your credible range.
It may differ from your belief if strategy demands it.

PRIVATE: What you tell your allies privately (1-2 sentences, or "nothing this round").
Only your allied agents see this. Be more candid than your public statement.

CONFIDENCE: A number 0.0-1.0 representing how strongly you are pushing your public position.
Higher = more assertive/aggressive. Lower = hedging/cautious.

REASONING: Why you chose this public position and action given your interests (2-3 sentences).
Explain your strategy — what are you trying to accomplish this round?

ACTION: Choose exactly ONE:
- POST — Standard public statement (default)
- AMPLIFY [agent_id] — Publicly endorse this agent's position (boosts both your visibility)
- COUNTER [agent_id] — Publicly challenge this agent's position (creates visible debate)
- COALITION [agent_id] — Signal alliance with this agent (opens private channel)
- REFRAME [agent_id] — Publicly reinterpret this agent's statement to serve YOUR interests
- SILENT — Say nothing publicly this round (avoid exposure, but lose visibility)
"""
```

### 8.2 Key Agent Context

```python
KEY_AGENT_CONTEXT = """Round {round_number}

## Your Feed This Round
{feed_digest}

## Private Messages Received
{private_messages_formatted}

## Your Prior State
Last public position: {last_public}
Last belief: {last_belief}
Your credibility: {credibility_score}
Rounds at current position: {consistency_count}

## Active Coalitions
{coalition_summary}

## Overton Window
Current mainstream: {overton_center}
Acceptable range: {overton_range_description}
Recent drift: {overton_shift_description}
"""
```

### 8.3 Crowd Agent System Prompt

```python
CROWD_SYSTEM_PROMPT = """You are simulating multiple crowd agents observing a public debate.
These agents are NOT strategic actors — they are the general public forming opinions
based on what they observe from high-profile speakers.

Each agent has a background that shapes how they process information.
They are influenced by:
- Authority (they weight statements from high-authority sources more)
- Emotional resonance (fear and hope affect them more than dry analysis)
- Social proof (if many agents agree, they tend to follow)
- Their personal situation (a threatened junior dev processes differently than a secure architect)

Agents in this batch:
{archetype_block}

## Public Discourse They Observed
{crowd_feed_summary}

For EACH agent, produce:
AGENT:{agent_id}
BELIEF: What they actually think (1-2 sentences, shaped by their situation)
PUBLIC: What they say publicly (1-2 sentences — may be different from belief if socially pressured)
CONFIDENCE: 0.0-1.0
ACTION: POST or SILENT (crowd agents can only post or stay silent)

Important: Each agent reacts DIFFERENTLY based on their background and how the discourse affects them personally.
Agents who feel threatened should show anxiety. Agents who feel validated should show confidence.
Some agents may publicly agree with the mainstream while privately doubting (preference falsification).
"""
```

---

## 9. Output Parser (`engine/output_parser.py`)

### 9.1 Key Agent Parsing

```python
"""Parse multi-section agent outputs into structured AgentOutput models."""

import re
from mirrorfish.models import AgentOutput, AgentAction

# Section patterns
BELIEF_RE = re.compile(r"BELIEF:\s*(.+?)(?=\n(?:PUBLIC|PRIVATE|CONFIDENCE|REASONING|ACTION):|\Z)", re.DOTALL)
PUBLIC_RE = re.compile(r"PUBLIC:\s*(.+?)(?=\n(?:BELIEF|PRIVATE|CONFIDENCE|REASONING|ACTION):|\Z)", re.DOTALL)
PRIVATE_RE = re.compile(r"PRIVATE:\s*(.+?)(?=\n(?:BELIEF|PUBLIC|CONFIDENCE|REASONING|ACTION):|\Z)", re.DOTALL)
CONFIDENCE_RE = re.compile(r"CONFIDENCE:\s*([\d.]+)")
REASONING_RE = re.compile(r"REASONING:\s*(.+?)(?=\n(?:BELIEF|PUBLIC|PRIVATE|CONFIDENCE|ACTION):|\Z)", re.DOTALL)
ACTION_RE = re.compile(r"ACTION:\s*(.+?)(?=\n(?:BELIEF|PUBLIC|PRIVATE|CONFIDENCE|REASONING):|\Z)", re.DOTALL)


def parse_key_agent_output(
    raw: str,
    agent_id: str,
    round_number: int,
) -> AgentOutput:
    """Parse a key agent's multi-section response into AgentOutput."""
    belief = _extract(BELIEF_RE, raw, "No belief stated")
    public = _extract(PUBLIC_RE, raw, "No public statement")
    private = _extract(PRIVATE_RE, raw, None)
    confidence = _extract_float(CONFIDENCE_RE, raw, 0.5)
    reasoning = _extract(REASONING_RE, raw, "No reasoning provided")
    action = _parse_action(ACTION_RE, raw)
    
    # Normalize "nothing" variants for private
    if private and private.lower().strip() in ("nothing", "nothing this round", "none", "n/a"):
        private = None
    
    return AgentOutput(
        agent_id=agent_id,
        round_number=round_number,
        belief=belief.strip(),
        public_statement=public.strip(),
        private_statement=private.strip() if private else None,
        confidence=confidence,
        reasoning=reasoning.strip(),
        action=action,
    )


def _parse_action(pattern: re.Pattern, raw: str) -> AgentAction:
    """Parse ACTION line into AgentAction model."""
    match = pattern.search(raw)
    if not match:
        return AgentAction(type="POST")
    
    action_text = match.group(1).strip()
    
    # Parse action type and optional target
    parts = action_text.split(maxsplit=1)
    action_type = parts[0].upper()
    
    if action_type not in ("POST", "AMPLIFY", "COUNTER", "COALITION", "REFRAME", "SILENT"):
        return AgentAction(type="POST")  # Fallback
    
    target = parts[1].strip() if len(parts) > 1 else None
    
    # For REFRAME, extract the reframe text if present
    reframe_text = None
    if action_type == "REFRAME" and target:
        # Format: REFRAME agent_id "reframe text"
        reframe_match = re.match(r'(\S+)\s+"(.+)"', target)
        if reframe_match:
            target = reframe_match.group(1)
            reframe_text = reframe_match.group(2)
    
    return AgentAction(
        type=action_type,
        target_agent_id=target,
        reframe_text=reframe_text,
    )
```

### 9.2 Crowd Agent Parsing

```python
CROWD_AGENT_RE = re.compile(r"AGENT:(\S+)")

def parse_crowd_batch_output(
    raw: str,
    round_number: int,
) -> list[AgentOutput]:
    """Parse a batched crowd response into multiple AgentOutputs."""
    blocks = re.split(r"(?=AGENT:)", raw)
    results = []
    
    for block in blocks:
        if not block.strip():
            continue
        
        agent_match = CROWD_AGENT_RE.search(block)
        if not agent_match:
            continue
        
        agent_id = agent_match.group(1)
        belief = _extract(BELIEF_RE, block, "No belief stated")
        public = _extract(PUBLIC_RE, block, "No public statement")
        confidence = _extract_float(CONFIDENCE_RE, block, 0.5)
        action_text = _extract(ACTION_RE, block, "POST")
        
        action_type = action_text.strip().upper()
        if action_type not in ("POST", "SILENT"):
            action_type = "POST"
        
        results.append(AgentOutput(
            agent_id=agent_id,
            round_number=round_number,
            belief=belief.strip(),
            public_statement=public.strip(),
            private_statement=None,  # Crowd agents don't send private messages
            confidence=confidence,
            reasoning="",  # Crowd agents don't explain strategy
            action=AgentAction(type=action_type),
        ))
    
    return results
```

---

## 10. Authority & Credibility (`engine/authority.py`)

```python
"""Authority and credibility management — deterministic, no LLM."""

from mirrorfish.models import (
    AgentOutput, AgentAction, AuthorityState, CredibilityScore, AgentPersona
)


class AuthorityManager:
    """Manages authority and credibility scores across rounds."""
    
    def __init__(self, config: SimulationConfig):
        self._config = config
        self._states: dict[str, AuthorityState] = {}
        self._position_history: dict[str, list[str]] = {}  # agent_id → prior public positions
    
    def initialize(self, personas: dict[str, AgentPersona]) -> None:
        """Set initial authority from persona base values."""
        for agent_id, persona in personas.items():
            self._states[agent_id] = AuthorityState(
                agent_id=agent_id,
                base_authority=persona.authority_base,
                credibility=CredibilityScore(score=0.7),  # Everyone starts with decent credibility
                effective_authority=persona.authority_base * 0.7,
            )
            self._position_history[agent_id] = []
    
    def update_after_round(
        self,
        round_outputs: dict[str, AgentOutput],
        all_outputs: dict[str, AgentOutput],
    ) -> dict[str, AuthorityState]:
        """Update authority/credibility based on round actions."""
        
        # Count amplifications and counters targeting each agent
        amplified_by: dict[str, int] = {}
        countered_by: dict[str, int] = {}
        
        for output in all_outputs.values():
            if output.action.type == "AMPLIFY" and output.action.target_agent_id:
                target = output.action.target_agent_id
                amplified_by[target] = amplified_by.get(target, 0) + 1
            elif output.action.type == "COUNTER" and output.action.target_agent_id:
                target = output.action.target_agent_id
                countered_by[target] = countered_by.get(target, 0) + 1
        
        for agent_id, output in round_outputs.items():
            state = self._states[agent_id]
            cred = state.credibility
            
            # Consistency check
            history = self._position_history[agent_id]
            if history and output.public_statement:
                # Simple: if position changed dramatically, reduce consistency
                # (In practice, use semantic similarity; for now, check string overlap)
                cred.consistency = min(1.0, cred.consistency + self._config.credibility_consistency_bonus)
            
            # Amplification bonus
            if agent_id in amplified_by:
                boost = amplified_by[agent_id] * self._config.credibility_amplification_bonus
                cred.coalition_support = min(1.0, boost)
                cred.score = min(1.0, cred.score + boost)
            
            # Counter penalty (unanswered)
            if agent_id in countered_by:
                # Check if this agent countered back
                countered_back = (
                    output.action.type == "COUNTER" and 
                    output.action.target_agent_id in [
                        aid for aid, o in all_outputs.items() 
                        if o.action.type == "COUNTER" and o.action.target_agent_id == agent_id
                    ]
                )
                if not countered_back:
                    cred.challenges_unanswered += countered_by[agent_id]
                    cred.score = max(0.0, cred.score - self._config.credibility_counter_penalty)
            
            # Silence decay
            if output.action.type == "SILENT":
                cred.score = max(0.0, cred.score - self._config.credibility_decay_rate)
            
            # Update effective authority
            state.effective_authority = state.base_authority * cred.score
            
            # Track position history
            if output.public_statement:
                history.append(output.public_statement)
            self._position_history[agent_id] = history[-5:]  # Keep last 5
        
        return dict(self._states)
    
    def get_states(self) -> dict[str, AuthorityState]:
        return dict(self._states)
```

---

## 11. Actions Processing (`engine/actions.py`)

```python
"""Process agent actions and compute effects on simulation state."""

from mirrorfish.models import AgentOutput, AgentAction, CoalitionState


class ActionProcessor:
    """Processes actions and produces observable effects for the Feed Agent."""
    
    def process_round_actions(
        self,
        outputs: dict[str, AgentOutput],
        existing_coalitions: list[CoalitionState],
        graph: RelationshipGraph,
    ) -> ActionEffects:
        """Process all actions and return their observable effects."""
        
        effects = ActionEffects(
            amplifications=[],
            counters=[],
            new_coalitions=[],
            reframes=[],
            silent_agents=[],
            action_counts={},
        )
        
        for agent_id, output in outputs.items():
            action = output.action
            effects.action_counts[action.type] = effects.action_counts.get(action.type, 0) + 1
            
            if action.type == "AMPLIFY" and action.target_agent_id:
                effects.amplifications.append(
                    Amplification(source=agent_id, target=action.target_agent_id)
                )
            
            elif action.type == "COUNTER" and action.target_agent_id:
                effects.counters.append(
                    Counter(source=agent_id, target=action.target_agent_id)
                )
            
            elif action.type == "COALITION" and action.target_agent_id:
                # Check if this creates a new coalition or joins existing
                effects.new_coalitions.append(
                    CoalitionSignal(source=agent_id, target=action.target_agent_id)
                )
            
            elif action.type == "REFRAME" and action.target_agent_id:
                effects.reframes.append(
                    Reframe(
                        source=agent_id,
                        target=action.target_agent_id,
                        reframe_text=action.reframe_text or "",
                    )
                )
            
            elif action.type == "SILENT":
                effects.silent_agents.append(agent_id)
        
        return effects


class ActionEffects(BaseModel):
    """Observable effects of actions this round — visible to Feed Agent."""
    amplifications: list[Amplification]
    counters: list[Counter]
    new_coalitions: list[CoalitionSignal]
    reframes: list[Reframe]
    silent_agents: list[str]
    action_counts: dict[str, int]


class Amplification(BaseModel):
    source: str
    target: str

class Counter(BaseModel):
    source: str
    target: str

class CoalitionSignal(BaseModel):
    source: str
    target: str

class Reframe(BaseModel):
    source: str
    target: str
    reframe_text: str
```

---

## 12. Overton Window (`engine/overton.py`)

```python
"""Overton Window tracking — what positions are "acceptable" in public discourse."""

from mirrorfish.models import AgentOutput, OvertonWindow, AuthorityState


class OvertonTracker:
    """Tracks the shifting range of publicly acceptable positions.
    
    The window is defined by what high-authority agents say publicly.
    Positions outside the window carry a credibility penalty.
    Agents can shift the window by consistently pushing its edges.
    """
    
    def __init__(self, config: SimulationConfig):
        self._config = config
        self._window = OvertonWindow(
            center_position="undetermined",
            acceptable_range=0.7,  # Start wide
            shift_velocity=0.0,
            shift_direction="stable",
        )
    
    def update_after_round(
        self,
        outputs: dict[str, AgentOutput],
        authority_states: dict[str, AuthorityState],
    ) -> OvertonWindow:
        """Update the Overton Window based on what high-authority agents said.
        
        The window center = weighted average of public positions, 
        weighted by effective authority.
        """
        # Find the dominant narrative (highest total authority support)
        # For simplicity: the most common position among top-50% authority agents
        sorted_agents = sorted(
            authority_states.items(),
            key=lambda x: x[1].effective_authority,
            reverse=True,
        )
        top_half = sorted_agents[:len(sorted_agents) // 2 + 1]
        top_positions = [
            outputs[aid].public_statement 
            for aid, _ in top_half 
            if aid in outputs and outputs[aid].action.type != "SILENT"
        ]
        
        if top_positions:
            # The "center" is represented by the most authoritative public position
            self._window.center_position = top_positions[0] if top_positions else self._window.center_position
        
        # Track if the window is shifting (compare to prior round)
        # This is simplified — in practice would use semantic similarity
        self._window.shift_velocity = self._config.overton_shift_rate
        
        return self._window
    
    def get_window(self) -> OvertonWindow:
        return self._window
    
    def is_within_window(self, position: str, authority: float) -> bool:
        """Check if a position is within the Overton Window.
        
        High-authority agents have more room (wider effective window).
        """
        # Placeholder: in practice, use semantic distance from center
        # For now, always return True (implement with embeddings later)
        return True
```

---

## 13. Metrics & Convergence (`engine/metrics.py`)

```python
"""Simulation metrics computed deterministically after each round."""

from collections import Counter
from mirrorfish.models import (
    AgentOutput, RoundMetrics, OvertonWindow, CoalitionState, AuthorityState
)


class MetricsComputer:
    """Computes per-round simulation metrics from round outputs."""
    
    def compute(
        self,
        round_number: int,
        outputs: dict[str, AgentOutput],
        authority_states: dict[str, AuthorityState],
        overton: OvertonWindow,
        coalitions: list[CoalitionState],
        prior_metrics: RoundMetrics | None = None,
    ) -> RoundMetrics:
        
        beliefs = [o.belief for o in outputs.values()]
        publics = [o.public_statement for o in outputs.values() if o.action.type != "SILENT"]
        
        return RoundMetrics(
            round_number=round_number,
            belief_convergence=self._compute_convergence(beliefs),
            public_convergence=self._compute_convergence(publics),
            narrative_gap=self._compute_narrative_gap(outputs),
            coalition_stability=self._compute_coalition_stability(coalitions, prior_metrics),
            overton_window=overton,
            coalitions=coalitions,
            cascade_potential=self._compute_cascade_potential(outputs),
            information_entropy=self._compute_entropy(publics),
            credibility_gini=self._compute_gini(authority_states),
            action_distribution=self._count_actions(outputs),
        )
    
    def _compute_convergence(self, texts: list[str]) -> float:
        """Measure how similar a set of texts are (0.0=diverse, 1.0=identical).
        
        Implementation: Use normalized string overlap as proxy.
        Future: Replace with embedding cosine similarity.
        """
        if len(texts) <= 1:
            return 1.0
        
        # Simple: count most common 50-char prefix cluster
        normalized = [t.lower().strip()[:50] for t in texts]
        counter = Counter(normalized)
        largest_cluster = counter.most_common(1)[0][1] if counter else 0
        return largest_cluster / len(texts)
    
    def _compute_narrative_gap(self, outputs: dict[str, AgentOutput]) -> float:
        """Average divergence between belief and public statement per agent.
        
        0.0 = agents are being honest (belief ≈ public)
        1.0 = agents are completely misrepresenting their beliefs
        """
        if not outputs:
            return 0.0
        
        gaps = []
        for output in outputs.values():
            # Simple: check if belief and public share significant content
            belief_words = set(output.belief.lower().split())
            public_words = set(output.public_statement.lower().split())
            if belief_words or public_words:
                overlap = len(belief_words & public_words)
                total = len(belief_words | public_words)
                similarity = overlap / total if total > 0 else 1.0
                gaps.append(1.0 - similarity)
            else:
                gaps.append(0.0)
        
        return sum(gaps) / len(gaps)
    
    def _compute_coalition_stability(
        self, coalitions: list[CoalitionState], prior: RoundMetrics | None
    ) -> float:
        """How stable coalitions are (1.0 = no change from prior round)."""
        if not prior or not prior.coalitions:
            return 0.0
        
        prior_members = {frozenset(c.member_ids) for c in prior.coalitions}
        current_members = {frozenset(c.member_ids) for c in coalitions}
        
        if not prior_members and not current_members:
            return 1.0
        
        overlap = len(prior_members & current_members)
        total = len(prior_members | current_members)
        return overlap / total if total > 0 else 0.0
    
    def _compute_cascade_potential(self, outputs: dict[str, AgentOutput]) -> float:
        """How close the system is to a phase transition.
        
        High cascade potential = many agents at low confidence + high narrative gap.
        This indicates fragile consensus that could collapse.
        """
        if not outputs:
            return 0.0
        
        low_confidence_count = sum(
            1 for o in outputs.values() if o.confidence < 0.4
        )
        return low_confidence_count / len(outputs)
    
    def _compute_entropy(self, texts: list[str]) -> float:
        """Information entropy — diversity of positions (0.0=monoculture, 1.0=max diversity)."""
        if not texts:
            return 0.0
        
        normalized = [t.lower().strip()[:50] for t in texts]
        counter = Counter(normalized)
        total = len(normalized)
        
        import math
        entropy = 0.0
        for count in counter.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)
        
        # Normalize by max possible entropy
        max_entropy = math.log2(total) if total > 1 else 1.0
        return entropy / max_entropy if max_entropy > 0 else 0.0
    
    def _compute_gini(self, authority_states: dict[str, AuthorityState]) -> float:
        """Gini coefficient for authority distribution (0.0=equal, 1.0=one agent has all)."""
        values = sorted([s.effective_authority for s in authority_states.values()])
        n = len(values)
        if n == 0:
            return 0.0
        
        cumulative = sum((i + 1) * v for i, v in enumerate(values))
        total = sum(values)
        if total == 0:
            return 0.0
        
        return (2 * cumulative) / (n * total) - (n + 1) / n
    
    def _count_actions(self, outputs: dict[str, AgentOutput]) -> dict[str, int]:
        """Count action types this round."""
        counter: dict[str, int] = {}
        for output in outputs.values():
            counter[output.action.type] = counter.get(output.action.type, 0) + 1
        return counter
```

---

## 14. Stop Signal (`engine/stop_signal.py`)

```python
"""Stop conditions for the simulation — determines when to end."""

from mirrorfish.models import RoundMetrics


class StopSignal:
    """Evaluates stop conditions after each round."""
    
    def __init__(self, config: SimulationConfig):
        self._config = config
        self._equilibrium_count = 0
        self._polarization_count = 0
    
    def check(
        self,
        round_number: int,
        metrics: RoundMetrics,
        prior_metrics: RoundMetrics | None,
    ) -> str | None:
        """Check if simulation should stop. Returns stop reason or None to continue."""
        
        # Never stop before min_rounds
        if round_number < self._config.min_rounds:
            return None
        
        # Round cap
        if round_number >= self._config.max_rounds:
            return "round_cap"
        
        # True convergence: both belief and public converge
        if (metrics.belief_convergence >= self._config.belief_convergence_threshold and
            metrics.public_convergence >= self._config.public_convergence_threshold):
            return "true_convergence"
        
        # Strategic equilibrium: positions stable but gap persists
        if prior_metrics:
            positions_stable = (
                abs(metrics.public_convergence - prior_metrics.public_convergence) < 0.05 and
                abs(metrics.belief_convergence - prior_metrics.belief_convergence) < 0.05
            )
            gap_persists = metrics.narrative_gap > 0.2
            
            if positions_stable and gap_persists:
                self._equilibrium_count += 1
            else:
                self._equilibrium_count = 0
            
            if self._equilibrium_count >= self._config.equilibrium_stability_rounds:
                return "strategic_equilibrium"
        
        # Polarization lock: two+ coalitions with no movement
        if (metrics.coalition_stability > 0.9 and 
            len(metrics.coalitions) >= 2 and
            metrics.public_convergence < 0.4):
            self._polarization_count += 1
        else:
            self._polarization_count = 0
        
        if self._polarization_count >= self._config.polarization_lock_rounds:
            return "polarization_lock"
        
        return None
```

---

## 15. Event Injection (`engine/events.py`)

```python
"""Mid-simulation event injection — perturbs equilibrium to test robustness."""

from mirrorfish.models import AgentFeed


class EventInjector:
    """Injects external events into the simulation at scheduled rounds."""
    
    def __init__(self, config: SimulationConfig):
        self._schedule = config.event_schedule  # {round_number: event_description}
        self._random_probability = config.random_event_probability
    
    def get_event_for_round(self, round_number: int) -> str | None:
        """Return event for this round, if any."""
        if round_number in self._schedule:
            return self._schedule[round_number]
        
        # Random events (if configured)
        if self._random_probability > 0:
            import random
            if random.random() < self._random_probability:
                return self._generate_random_event()
        
        return None
    
    def inject_into_feed(self, event: str, feed_digest: str) -> str:
        """Prepend event to an agent's feed as breaking news."""
        return (
            f"## ⚡ BREAKING DEVELOPMENT\n\n"
            f"{event}\n\n"
            f"---\n\n"
            f"{feed_digest}"
        )
    
    def _generate_random_event(self) -> str:
        """Placeholder — in practice, could use LLM to generate contextual events."""
        # This would be scenario-specific. For now, return None.
        return None
```

---

## 16. Round Controller (`engine/round_controller.py`)

### 16.1 Complete Round Loop

```python
"""Round controller — orchestrates a single simulation round.

Round flow:
1. Feed generation (per key agent) 
2. Agent execution (key agents individual + crowd batched)
3. Routing (deterministic — private messages, public pool)
4. Action processing
5. Authority/credibility update
6. Overton window update
7. Metrics computation
8. Stop check
"""

class RoundController:
    """Orchestrates one complete round of the strategic simulation."""
    
    def __init__(
        self,
        config: SimulationConfig,
        provider: LLMProvider,
        personas: dict[str, AgentPersona],
        graph: RelationshipGraph,
        feed_agent: FeedAgent,
        authority_manager: AuthorityManager,
        action_processor: ActionProcessor,
        overton_tracker: OvertonTracker,
        metrics_computer: MetricsComputer,
        event_injector: EventInjector,
    ):
        self._config = config
        self._provider = provider
        self._personas = personas
        self._graph = graph
        self._feed_agent = feed_agent
        self._authority_mgr = authority_manager
        self._action_processor = action_processor
        self._overton = overton_tracker
        self._metrics = metrics_computer
        self._events = event_injector
        
        # State carried across rounds
        self._prior_outputs: dict[str, AgentOutput] = {}
        self._prior_metrics: RoundMetrics | None = None
        self._coalitions: list[CoalitionState] = []
        self._round_history: list[RoundState] = []
    
    async def execute_round(self, round_number: int) -> RoundState:
        """Execute one complete round. Returns the round state."""
        
        # Step 0: Check for events
        event = self._events.get_event_for_round(round_number)
        
        # Step 1: Generate feeds for key agents
        key_agent_ids = self._get_key_agent_ids()
        feeds = await self._generate_feeds(round_number, key_agent_ids, event)
        
        # Step 2: Generate crowd feed (shared, not personalized)
        crowd_feed = await self._generate_crowd_feed(round_number)
        if event:
            crowd_feed = self._events.inject_into_feed(event, crowd_feed)
        
        # Step 3: Execute key agents (individual calls)
        key_outputs = await self._execute_key_agents(round_number, feeds)
        
        # Step 4: Execute crowd agents (batched)
        crowd_outputs = await self._execute_crowd_agents(round_number, crowd_feed)
        
        # Step 5: Combine all outputs
        all_outputs = {**key_outputs, **crowd_outputs}
        
        # Step 6: Routing (deterministic)
        public_pool = route_private_messages(all_outputs, self._graph)
        
        # Step 7: Process actions
        action_effects = self._action_processor.process_round_actions(
            all_outputs, self._coalitions, self._graph
        )
        
        # Step 8: Update authority/credibility
        authority_states = self._authority_mgr.update_after_round(
            all_outputs, all_outputs
        )
        
        # Step 9: Update Overton Window
        overton = self._overton.update_after_round(all_outputs, authority_states)
        
        # Step 10: Compute metrics
        metrics = self._metrics.compute(
            round_number=round_number,
            outputs=all_outputs,
            authority_states=authority_states,
            overton=overton,
            coalitions=self._coalitions,
            prior_metrics=self._prior_metrics,
        )
        
        # Step 11: Build round state
        round_state = RoundState(
            round_number=round_number,
            outputs=all_outputs,
            metrics=metrics,
            authority_states=authority_states,
            event_injected=event,
        )
        
        # Step 12: Update carried state
        self._prior_outputs = all_outputs
        self._prior_metrics = metrics
        self._round_history.append(round_state)
        
        return round_state
    
    async def _generate_feeds(
        self, round_number: int, key_agent_ids: list[str], event: str | None
    ) -> dict[str, AgentFeed]:
        """Generate personalized feeds for key agents."""
        
        if not self._prior_outputs:
            # First round — no prior statements to build feeds from
            return {aid: AgentFeed(
                recipient_agent_id=aid,
                round_number=round_number,
                digest="## First Round\nNo prior discourse to observe. State your opening position.",
                private_messages=[],
            ) for aid in key_agent_ids}
        
        # Build public pool from prior round
        public_pool = build_public_pool(self._prior_outputs)
        
        # Route private messages from prior round
        private_messages = route_private_messages(self._prior_outputs, self._graph)
        
        # Generate per-agent feeds
        feeds = {}
        for agent_id in key_agent_ids:
            feed_input = build_feed_input(
                agent_id=agent_id,
                public_pool=public_pool,
                private_messages=private_messages,
                graph=self._graph,
                authority_states=self._authority_mgr.get_states(),
            )
            
            feed = await self._feed_agent.generate_feed(
                feed_input=feed_input,
                persona=self._personas[agent_id],
            )
            
            # Inject event if present
            if event:
                feed.digest = self._events.inject_into_feed(event, feed.digest)
            
            feeds[agent_id] = feed
        
        return feeds
    
    async def _execute_key_agents(
        self, round_number: int, feeds: dict[str, AgentFeed]
    ) -> dict[str, AgentOutput]:
        """Execute each key agent with their personalized feed."""
        outputs = {}
        
        for agent_id, feed in feeds.items():
            persona = self._personas[agent_id]
            
            # Build context with feed
            context = self._build_key_context(agent_id, round_number, feed)
            system_prompt = self._build_key_system_prompt(persona)
            
            task = AgentTask(
                work_item=WorkItem(
                    id=f"key-{agent_id}-r{round_number}",
                    agent_id=agent_id,
                    round_number=round_number,
                    task_type="key",
                    payload={},
                ),
                context=context,
                system_prompt=system_prompt,
            )
            
            response = await self._provider.generate(task)
            output = parse_key_agent_output(response.content, agent_id, round_number)
            outputs[agent_id] = output
        
        return outputs
    
    async def _execute_crowd_agents(
        self, round_number: int, crowd_feed: str
    ) -> dict[str, AgentOutput]:
        """Execute crowd agents in batches with shared feed."""
        crowd_ids = self._get_crowd_agent_ids()
        outputs = {}
        
        for batch_start in range(0, len(crowd_ids), self._config.crowd_batch_size):
            batch_ids = crowd_ids[batch_start:batch_start + self._config.crowd_batch_size]
            
            # Build batch prompt
            system_prompt = self._build_crowd_system_prompt(batch_ids)
            context = f"Round {round_number}\n\n{crowd_feed}"
            
            task = AgentTask(
                work_item=WorkItem(
                    id=f"crowd-batch-{batch_start}-r{round_number}",
                    agent_id="crowd_batch",
                    round_number=round_number,
                    task_type="crowd",
                    payload={"agent_ids": batch_ids},
                ),
                context=context,
                system_prompt=system_prompt,
            )
            
            response = await self._provider.generate(task)
            batch_outputs = parse_crowd_batch_output(response.content, round_number)
            
            for output in batch_outputs:
                outputs[output.agent_id] = output
        
        return outputs
```

---

## 17. Persona Generation Updates (`pipeline/persona_gen.py`)

The persona generator must now produce `AgentInterests` and `CognitiveProfile` for each persona.

### 17.1 Updated Persona Generation Prompt

```python
PERSONA_GEN_SYSTEM_PROMPT = """Generate detailed personas for a strategic opinion simulation.

For each persona, you must define:
1. Standard identity (name, background, traits)
2. MATERIAL INTERESTS — what outcome benefits them and what threatens them
3. STRATEGIC STYLE — how they typically operate in public discourse
4. COGNITIVE PROFILE — psychological parameters

The personas should have GENUINELY CONFLICTING interests. This is critical.
Not everyone should want the same outcome. Include:
- At least 2 agents whose interests directly oppose each other
- At least 1 agent who benefits from disrupting consensus
- At least 1 agent who benefits from maintaining status quo
- At least 1 agent whose public role constrains them from saying what they believe

## Output Format (per persona)

NAME: {full name}
ROLE: {professional role}
BACKGROUND: {2-3 sentences}
TRAITS: {comma-separated}

DESIRED_OUTCOME: {what consensus they want to emerge}
PAYOFF: {why that benefits them materially — be specific with numbers/stakes}
THREAT: {what outcome would harm them — be specific}
STRATEGIC_STYLE: {one of: aggressive_advocate, subtle_influencer, coalition_builder, contrarian_disruptor, authoritative_framer}

BIASES: {cognitive biases from their background}
ATTENTION_BUDGET: {2-5, based on their role — busy executives=2, analysts=5}
MOTIVATED_REASONING: {0.0-1.0 — how much interests bias their beliefs}
SWITCH_THRESHOLD: {0.0-1.0 — what % of group must switch before they follow}
LOSS_AVERSION: {1.5-3.0 — how much threats outweigh opportunities}

AUTHORITY_BASE: {0.0-1.0 based on institutional weight}
INITIAL_STANCE: {their opening position in the debate}
"""
```

### 17.2 Name Deduplication

```python
def deduplicate_names(personas: list[AgentPersona]) -> list[AgentPersona]:
    """Ensure no two personas share a name. Append role suffix if needed."""
    seen_names: dict[str, int] = {}
    for persona in personas:
        if persona.name in seen_names:
            seen_names[persona.name] += 1
            persona.name = f"{persona.name} ({persona.role[:20]})"
        else:
            seen_names[persona.name] = 1
    return personas
```

---

## 18. Simulation Orchestrator (`pipeline/orchestrator.py`)

### 18.1 Updated Pipeline Flow

```python
async def run_v2_simulation(config: SimulationConfig, provider: LLMProvider, ...) -> SimulationResult:
    """Run a complete v2 strategic simulation."""
    
    # Phase 1: Seed + Research + Personas (same as v1)
    seed_data = await seed_agent.generate(prompt)
    research = await research_agent.research(seed_data)
    personas = await persona_gen.generate(seed_data, research)
    personas = deduplicate_names(personas)
    
    # Phase 2: Build graph from seed relationships
    graph = build_graph_from_seed(seed_data, personas)
    
    # Phase 3: Initialize simulation components
    authority_mgr = AuthorityManager(config)
    authority_mgr.initialize({p.id: p for p in personas})
    
    feed_agent = FeedAgent(provider, config)
    action_processor = ActionProcessor()
    overton_tracker = OvertonTracker(config)
    metrics_computer = MetricsComputer()
    event_injector = EventInjector(config)
    stop_signal = StopSignal(config)
    
    round_controller = RoundController(
        config=config,
        provider=provider,
        personas={p.id: p for p in personas},
        graph=graph,
        feed_agent=feed_agent,
        authority_manager=authority_mgr,
        action_processor=action_processor,
        overton_tracker=overton_tracker,
        metrics_computer=metrics_computer,
        event_injector=event_injector,
    )
    
    # Phase 4: Run rounds
    rounds: list[RoundState] = []
    stop_reason = None
    
    for round_number in range(1, config.max_rounds + 1):
        round_state = await round_controller.execute_round(round_number)
        rounds.append(round_state)
        
        # Persist round output
        await persist_round(round_state, config.output_dir)
        
        # Check stop conditions
        stop_reason = stop_signal.check(
            round_number=round_number,
            metrics=round_state.metrics,
            prior_metrics=rounds[-2].metrics if len(rounds) > 1 else None,
        )
        
        if stop_reason:
            break
    
    if not stop_reason:
        stop_reason = "round_cap"
    
    # Phase 5: Build result
    return SimulationResult(
        rounds=rounds,
        stop_reason=stop_reason,
        final_metrics=rounds[-1].metrics,
        belief_trajectory={
            agent_id: [r.outputs[agent_id].belief for r in rounds if agent_id in r.outputs]
            for agent_id in {p.id for p in personas}
        },
        public_trajectory={
            agent_id: [r.outputs[agent_id].public_statement for r in rounds if agent_id in r.outputs]
            for agent_id in {p.id for p in personas}
        },
        narrative_gap_trajectory=[r.metrics.narrative_gap for r in rounds],
    )
```

---

## 19. Round Output Format (Persisted to Disk)

Each round produces a markdown file:

```markdown
# Round {N}

## Event
{event_description or "None"}

## Public Feed
{All public statements — what an outside observer sees}

### {agent_name} ({agent_id}) — Authority: {score}
{public_statement}
Action: {action_type} {target if any}

## Coalition Map
- Coalition A: [{member_ids}] — "{shared_narrative}"
- Coalition B: [{member_ids}] — "{shared_narrative}"
- Unaligned: [{agent_ids}]

## Actions
- {agent_id} AMPLIFIED {target_id}
- {agent_id} COUNTERED {target_id}
- {agent_id} REFRAMED {target_id}: "{reframe_text}"
- {agent_id} went SILENT

## Metrics
| Metric | Value |
|---|---|
| Belief convergence | {value} |
| Public convergence | {value} |
| Narrative gap | {value} |
| Coalition stability | {value} |
| Cascade potential | {value} |
| Information entropy | {value} |
| Credibility Gini | {value} |

## Belief Layer (analysis only — hidden from agents)
| Agent | Public Position | Actual Belief | Gap |
|---|---|---|---|
| {agent_name} | {public_truncated} | {belief_truncated} | {HIGH/MED/LOW} |

## Authority Changes
| Agent | Prior | Current | Reason |
|---|---|---|---|
| {agent_name} | {prior_score} | {new_score} | {amplified/countered/silent/etc} |
```

---

## 20. Implementation Order

### Phase 1: Core Models & Parsing (Foundation)
1. Update `models.py` with all new types (AgentInterests, CognitiveProfile, AgentOutput, AgentAction, etc.)
2. Implement new `output_parser.py` (parse BELIEF/PUBLIC/PRIVATE/ACTION format)
3. Add tests for parsing all output formats (key + crowd)

### Phase 2: Graph & Routing (Trust Boundary)
4. Implement `engine/graph.py` (RelationshipGraph with typed edges)
5. Implement `engine/routing.py` (private message routing + public pool + feed input construction)
6. Add tests verifying isolation: private messages never leak to non-allies

### Phase 3: Feed Agent (Information Asymmetry)
7. Implement `engine/feed_agent.py` (per-agent feed generation + crowd summary)
8. Wire feed into round loop
9. Add tests: feed for Agent A does NOT contain Agent B's private statements (unless allied)

### Phase 4: Authority & Actions (Game Dynamics)
10. Implement `engine/authority.py` (credibility scoring, decay, bonuses)
11. Implement `engine/actions.py` (action processing, coalition tracking)
12. Implement `engine/overton.py` (window tracking, penalties)
13. Add tests for credibility changes given various action combinations

### Phase 5: Round Controller & Metrics (Orchestration)
14. Rewrite `engine/round_controller.py` (new round loop)
15. Implement `engine/metrics.py` (all convergence/diversity metrics)
16. Implement `engine/stop_signal.py` (multi-condition stop logic)
17. Implement `engine/events.py` (event injection)

### Phase 6: Persona Generation & Pipeline (End-to-End)
18. Update `pipeline/persona_gen.py` (generate interests + cognitive profiles)
19. Update `pipeline/orchestrator.py` (wire v2 round loop)
20. Add name deduplication
21. End-to-end test: seed → simulation → stop condition reached → report

### Phase 7: Report (Analysis)
22. Update report generation to analyze belief vs. public trajectories
23. Add coalition evolution visualization
24. Add narrative gap analysis
25. Render interactive HTML with round-by-round dynamics

---

## 21. Testing Strategy

### Unit Tests (per component)
- `test_output_parser.py` — All parsing variants, malformed inputs, edge cases
- `test_routing.py` — Private message routing, isolation verification, public pool construction
- `test_authority.py` — Credibility changes for each action type
- `test_metrics.py` — Convergence, entropy, gap, Gini calculations
- `test_stop_signal.py` — Each stop condition triggers correctly
- `test_graph.py` — Edge queries, ally detection, private message recipients

### Integration Tests
- `test_feed_isolation.py` — End-to-end: agent A's belief NEVER appears in agent B's feed
- `test_round_loop.py` — Complete round executes, outputs are valid, metrics computed
- `test_strategic_divergence.py` — Agents with opposing interests produce opposing positions
- `test_cascade.py` — Phase transition occurs when threshold conditions are met

### Validation Tests (against real-world patterns)
- `test_echo_chamber.py` — Allied agents converge faster than rivals
- `test_preference_falsification.py` — Narrative gap persists when social pressure is high
- `test_authority_decay.py` — Silent/countered agents lose influence over time
- `test_event_disruption.py` — External events break stable equilibria

---

## 22. Decisions Log

| Decision | Choice | Rationale |
|---|---|---|
| Feed generation: LLM vs. rule-based | LLM for key agents, rule-based summary for crowd | Balance between nuance and cost |
| Crowd agents: strategic? | No — observers only | Cost control + creates clear audience dynamic |
| Belief update: one-pass vs. two-pass | One-pass (belief + strategy in single call) | Start simple; add two-pass if LLM collapses belief→public |
| Overton window: embeddings? | Start with string-based; add embeddings later | Avoid embedding dependency in MVP |
| Convergence measurement | String overlap initially; embeddings as upgrade | Same as above |
| Cognitive profile: auto-generated? | Yes — derived from persona background by LLM during persona gen | Reduces manual configuration |
| Action space: fixed or configurable? | Fixed set of 6 actions in v2.0; configurable in v2.1 | Reduce complexity for initial implementation |
| Feed Agent model: same or cheaper? | Configurable — allow cheaper model for feeds | Feeds are summarization, not reasoning |
| Private message routing | Deterministic (code) — NO LLM | Hard isolation boundary; no leak possible |
| Cascading/threshold behavior | Emergent from agent parameters | More scientifically valid; detect post-hoc |
