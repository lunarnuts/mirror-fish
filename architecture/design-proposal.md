# Mirrorfish v2: Strategic Opinion Simulation

## Problem Statement

Mirrorfish v1 produces well-structured simulations that converge to consensus in Round 1 and repeat for N rounds. Agents lack material interests, can't see each other's statements, have no strategic incentive to disagree, and produce identical opinions regardless of how many rounds run.

The core issue: agents are **pollsters** (reporting beliefs in isolation) when they should be **strategic actors** (competing to shift consensus toward outcomes that benefit them).

---

## Design Principles

1. **Agents have interests, not just opinions** — What outcome an agent *wants* matters more than what they *believe*
2. **Information asymmetry drives disagreement** — Agents see different things, framed differently, leading to genuinely divergent positions
3. **Isolation by construction** — Private information is never leaked; enforced by code boundaries, not LLM self-censorship
4. **The LLM simulates the algorithm** — A Feed Agent replaces social media infrastructure through summarization and curation
5. **Relationship graph drives everything** — Edge types determine information routing, framing, and strategic dynamics

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                         ROUND N                                   │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  AGENT EXECUTION (per agent, isolated LLM calls)            │ │
│  │                                                              │ │
│  │  Input:  persona + interests + feed_in + private_messages   │ │
│  │                                                              │ │
│  │  Output: belief (internal)                                   │ │
│  │          public_statement (broadcast)                        │ │
│  │          private_statement (routed to allies only)           │ │
│  │          action (amplify/attack/stay silent/coalition signal)│ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                    │
│                              ▼                                    │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  ROUTING LAYER (deterministic, no LLM)                      │ │
│  │                                                              │ │
│  │  1. Collect all public_statements → public pool              │ │
│  │  2. Route private_statements by graph edges → per-agent DMs │ │
│  │  3. Update authority scores based on actions                 │ │
│  │  4. Record beliefs for final analysis (never shared)        │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                    │
│                              ▼                                    │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  FEED AGENT (per-agent LLM call, isolated context)          │ │
│  │                                                              │ │
│  │  Input:  public pool                                         │ │
│  │          + private messages FOR THIS AGENT ONLY              │ │
│  │          + this agent's relationship graph edges             │ │
│  │          + authority scores                                  │ │
│  │                                                              │ │
│  │  Output: tailored feed digest for this agent                │ │
│  │          (becomes feed_in for Round N+1)                     │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                    │
└──────────────────────────────┼────────────────────────────────────┘
                               ▼
                         ROUND N+1
```

---

## The Three-Layer Agent Mind

Each agent maintains three distinct output layers per round:

| Layer | Visibility | Purpose | Persisted |
|---|---|---|---|
| **Belief** | Agent only (never shared) | What they actually think is true | Yes — for final analysis |
| **Private** | Allied agents via graph routing | Coordination, real assessments shared with trusted parties | Yes — routed mechanically |
| **Public** | All agents via Feed Agent | Strategic positioning, narrative shaping, image management | Yes — enters public pool |

### Why Three Layers Matter

The gap between belief and public statement is where strategic behavior lives:
- A VC *believes* the market is frothy → *publicly* says "AI is inevitable" (protects portfolio)
- A short-seller *believes* AI tools are useful → *publicly* highlights failures (drives price down)
- A junior dev *believes* they're being displaced → *publicly* projects adaptability (hiring managers watch)

Without this split, LLMs produce "honest balanced analysis" from every agent, which converges immediately.

---

## Material Interests

### Addition to AgentPersona

```python
class AgentPersona(BaseModel):
    # ... existing fields ...
    interests: AgentInterests | None = None

class AgentInterests(BaseModel):
    """What outcome this agent wants and why."""
    desired_outcome: str          # What consensus they want to emerge
    payoff: str                   # Why that outcome benefits them materially
    threat: str                   # What outcome would harm them
    strategic_style: str          # How they operate (aggressive advocate, subtle influencer, coalition builder, contrarian disruptor)
```

### Examples

| Agent | Desired Outcome | Payoff | Threat | Style |
|---|---|---|---|---|
| VC (AI bull) | "AI will replace most coding" | $500M fund returns depend on this narrative | Regulatory slowdown, public backlash | Aggressive advocate |
| Short-seller | "AI tools are overhyped" | Short positions pay off on correction | Continued hype cycle, more VC pumping | Contrarian disruptor |
| Enterprise CTO | "Gradual managed transition" | Justifies 3-year transformation budget | Either extreme (full automation = no budget needed; failure = wasted spend) | Coalition builder |
| Displaced junior | "Companies must invest in retraining" | Career survival | "Adapt or die" narrative that blames individuals | Subtle influencer |
| Senior architect | "Human judgment remains essential" | Preserves role and compensation | Full automation narrative | Authoritative framing |

---

## Relationship Graph → Feed Routing

### Edge Type Semantics

| Edge Type | Feed Agent Behavior for Target |
|---|---|
| `disrupts` | Source's posts framed as urgent threats requiring response |
| `enables` | Source's posts framed as allied/supportive; private channel open |
| `depends_on` | Source's posts given high priority — constrains this agent's options |
| `competes_with` | Source's posts framed as rival narrative to counter |
| `influences` | Source's posts weighted heavily in belief updates |
| `employs` | Source's posts constrain what this agent can say publicly |
| `regulates` | Source's posts carry authority weight; framed as risk/constraint |

### Private Message Routing Rule

```
Agent A can send private messages to Agent B if and only if:
  - A enables B, OR
  - B enables A, OR
  - A and B share a mutual "enables" edge with any third agent (coalition proximity)
```

All other routing is public-only. This is enforced mechanically — no LLM involved.

---

## Feed Agent Design

### Input Construction (Per Recipient)

For each agent, the Feed Agent receives ONLY:

```
AUTHORIZED INPUTS for {agent_id}:

## Public Statements (all agents)
{all public_statements from this round}

## Private Messages (allies only)
{private_statements from graph-connected allies}

## Relationship Context
Threats to you: [agent_ids where edge = disrupts→you]
Your allies: [agent_ids where edge = enables↔you]  
You depend on: [agent_ids where edge = you depends_on→them]
Your rivals: [agent_ids where edge = competes_with↔you]
Authorities over you: [agent_ids where edge = regulates/employs→you]
You influence: [agent_ids where edge = you influences→them]

## Authority Scores
{agent_id: score for all agents}

## Task
Construct {agent_id}'s information feed for this round.
- Threats should feel urgent
- Allied content should reinforce shared narrative
- Rival content should provoke counter-positioning
- Authority content should feel constraining
- Higher-authority agents' posts get more prominence
- Agents with no graph connection get minimal/no visibility
- Do NOT editorialize or infer hidden motivations — report what was said
```

### What the Feed Agent Does NOT Receive

- Any agent's `belief` layer (never)
- `private_statements` from non-allied agents (never)
- Feed content generated for other agents (never)
- The Feed Agent is unaware of other agents' interests/utility functions

### Isolation Guarantee

```
Information boundary enforced BEFORE the LLM call:
  ✓ Code filters what goes into the prompt
  ✓ LLM works only with authorized information
  ✗ We do NOT give LLM everything and ask it to filter
```

---

## Agent Execution Prompt

### System Prompt Structure

```
You are {name}, a {role}.
Background: {background}
Traits: {traits}

## Your Material Interests
You WANT the group to conclude: {desired_outcome}
Because: {payoff}
You are THREATENED by: {threat}
Your style: {strategic_style}

## Constraints
- Your PUBLIC statements must serve your interests
- Your PUBLIC image must remain consistent with your role ({role})
- Wild claims that contradict your established credibility will be discounted
- You CAN say different things publicly vs privately vs what you believe

## Output Format (all three required)

BELIEF: What you actually think is true based on all evidence (2-3 sentences)
This is your internal assessment. No one else sees this. Be honest here.

PUBLIC: What you say to the group (2-3 sentences)  
This goes on the public feed. It should serve your interests.
It may differ from your belief if strategy demands it.

PRIVATE: What you tell your allies privately (1-2 sentences, or "nothing")
Only your allied agents see this. Be candid.

CONFIDENCE: 0.0-1.0 (on your public position — how strongly you're pushing it)

REASONING: Why you chose this public position given your interests (2-3 sentences)

ACTION: One of: AMPLIFY {agent_id}, COUNTER {agent_id}, COALITION {agent_id}, SILENT, POST
```

### Context Structure

```
Round {N}

## Your Feed This Round
{feed digest from Feed Agent — what you observed}

## Private Messages Received
{mechanically routed private statements from allies}

## Your Prior State
Your last public position: {from previous round}
Your last belief: {from previous round}
Your credibility score: {current}
```

---

## Authority & Credibility System

### Authority (Static + Slow-Moving)

Base authority derived from role:
- Institutional (Enterprise, Regulatory): high base authority
- Expert (Senior Architect, Research): high base authority
- Financial (VC, Investors): medium-high authority
- Individual (Junior Dev, Mid-Career): low base authority
- Anonymous (Short-seller persona): very low authority

Authority affects how much weight the Feed Agent gives their public statements in others' feeds.

### Credibility (Dynamic, Per Round)

```python
class CredibilityScore(BaseModel):
    score: float          # 0.0 - 1.0
    consistency: float    # How stable their public positions have been
    prediction_accuracy: float  # If they made falsifiable claims, were they right?
    coalition_size: float # How many agents amplify them
```

Credibility changes:
- **Increases**: Position is amplified by multiple agents; predictions validated; consistent over time
- **Decreases**: Contradicts own prior public statements; claims challenged without counter; coalition shrinks
- **Spent**: Making extreme claims costs credibility. High-credibility agents have more room to push narratives.

### Image Constraint

An agent's `strategic_style` + prior public positions create an **image envelope** — the range of things they can credibly say:

- A "measured data-driven" architect can't suddenly scream "AI IS A SCAM" → credibility penalty
- But they CAN drift: "I'm seeing some concerning signals..." → "The data isn't supporting early claims..." → "I've revised my position significantly"
- The Feed Agent and other agents should notice and react to inconsistency

---

## Actions & Strategic Moves

Each round, agents choose one action in addition to their statement:

| Action | Effect |
|---|---|
| `POST` | Standard — public statement enters the pool |
| `AMPLIFY {agent_id}` | Publicly endorses that agent's position; boosts their visibility in others' feeds |
| `COUNTER {agent_id}` | Publicly challenges that agent's position; both get high visibility |
| `COALITION {agent_id}` | Signals alliance; opens private channel if not already connected |
| `SILENT` | Says nothing publicly this round; avoids exposure but loses visibility |

Actions create **observable dynamics**:
- If 3 VCs all AMPLIFY each other → the Feed Agent surfaces this as a coordinated push → skeptics react
- If a short-seller COUNTERs the VC → both positions get prominent placement → the debate becomes visible to everyone
- If an agent goes SILENT after being countered → Feed Agent may note the absence → interpreted as backing down

---

## Information Flow Diagram (Single Round)

```
                    ┌─────────────┐
                    │  ROUND N-1  │
                    │  Outputs    │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
         ┌────────┐  ┌─────────┐  ┌────────┐
         │beliefs │  │ public  │  │private │
         │(stored)│  │  pool   │  │messages│
         └────────┘  └────┬────┘  └───┬────┘
              │            │           │
              │            │     ┌─────▼──────┐
              │            │     │  MECHANICAL │
              │            │     │  ROUTING    │
              │            │     │  (by graph) │
              │            │     └─────┬──────┘
              │            │           │
              │      ┌─────▼───────────▼─────┐
              │      │     FEED AGENT          │
              │      │  (per-agent, isolated)  │
              │      │                         │
              │      │  Sees: public pool +    │
              │      │  authorized private +   │
              │      │  graph edges +          │
              │      │  authority scores       │
              │      │                         │
              │      │  Does NOT see: beliefs, │
              │      │  other feeds, non-ally  │
              │      │  private messages       │
              │      └────────────┬────────────┘
              │                   │
              │                   ▼
              │         ┌──────────────────┐
              │         │  Per-agent feed   │
              │         │  digests          │
              │         └────────┬─────────┘
              │                  │
              ▼                  ▼
         ┌───────────────────────────────────┐
         │        ROUND N AGENT EXECUTION    │
         │                                    │
         │  Each agent receives:              │
         │    - Their persona + interests     │
         │    - Their tailored feed           │
         │    - Private messages (from allies)│
         │    - Their prior belief + position │
         │    - Their credibility score       │
         │                                    │
         │  Each agent produces:              │
         │    - Belief (internal)             │
         │    - Public statement              │
         │    - Private statement             │
         │    - Action                        │
         └───────────────────────────────────┘
```

---

## Context Isolation Rules (Hard Boundaries)

### What Must NEVER Cross Boundaries

| Data | Can go to Feed Agent? | Can go to other agents? | Persisted for analysis? |
|---|---|---|---|
| Agent belief | NO | NO | YES |
| Agent public statement | YES (in public pool) | YES (via Feed Agent) | YES |
| Agent private statement | YES (if recipient is ally) | YES (if ally, via mechanical routing) | YES |
| Agent interests/utility | NO | NO | YES |
| Feed generated for Agent A | NO (not sent to other feed calls) | NO (only Agent A sees it) | YES |
| Authority scores | YES | YES (via feed framing) | YES |
| Credibility scores | YES | YES (via feed framing) | YES |

### Enforcement

```python
def build_feed_context(agent_id: str, round_outputs: dict, graph: Graph) -> str:
    """Build Feed Agent input for a single agent. 
    
    ISOLATION: Only includes information this agent is authorized to see.
    This function IS the trust boundary.
    """
    # Public pool — everyone sees all public statements
    public_pool = {aid: out.public_statement for aid, out in round_outputs.items()}
    
    # Private messages — ONLY from allies (mechanical routing)
    allies = graph.get_allies(agent_id)
    private_messages = {
        aid: out.private_statement 
        for aid, out in round_outputs.items() 
        if aid in allies and out.private_statement
    }
    
    # Graph edges — this agent's relationships
    edges = graph.get_edges_for(agent_id)
    
    # Authority scores — public knowledge
    authority = get_authority_scores()
    
    # EXCLUDED: beliefs, non-ally private messages, other agents' feeds
    return format_feed_prompt(agent_id, public_pool, private_messages, edges, authority)
```

---

## Cost Model

### Per Round

| Component | LLM Calls | Notes |
|---|---|---|
| Key agent execution | K calls | K = number of key agents (e.g., 5) |
| Crowd agent execution | ceil(C / batch_size) | C = crowd agents, batched |
| Feed generation | K + C calls | One per agent (isolation requirement) |
| Routing | 0 | Mechanical, deterministic |

**Total per round:** ~2× current cost (agents + feed generation)

### Optimization Options

| Optimization | Isolation impact | Cost saving |
|---|---|---|
| Batch crowd feeds (same archetype) | Slight risk — same-archetype agents may share context | ~60% reduction in feed calls |
| Skip feed for crowd agents (they just observe key agent feeds) | None — crowd agents are consumers, not strategic actors | ~70% reduction in feed calls |
| Feed Agent uses cheaper/faster model | None — isolation is in code, not prompt quality | ~40% cost reduction on feed calls |
| Generate feeds every 2 rounds instead of every round | Reduced dynamism but no leak risk | 50% reduction |

**Recommended:** Skip per-agent feeds for crowd agents. Give them a generic "public summary" feed. Only key agents (strategic actors) need tailored, graph-aware feeds.

Revised cost: K key-agent feeds + K key-agent executions + batched crowd executions = roughly 2K + ceil(C/batch) calls per round. For 5 key + 40 crowd = ~14 calls/round vs current ~9.

---

## Convergence Redefined

### Current (v1)
Convergence = agents' public positions cluster into similar strings.

### Proposed (v2)
Convergence should be measured on **beliefs**, not public statements:

```python
class ConvergenceState(BaseModel):
    belief_convergence: float      # Are agents privately agreeing?
    public_convergence: float      # Are public narratives aligning?
    narrative_gap: float           # How far are public statements from private beliefs?
    coalition_stability: float     # Have alliance patterns stabilized?
```

The simulation is interesting when:
- `belief_convergence` is high but `public_convergence` is low → agents privately agree but strategically maintain disagreement (e.g., short-seller knows AI works but keeps attacking publicly)
- `belief_convergence` is low but `public_convergence` is high → manufactured consensus that doesn't reflect actual stakeholder beliefs (dangerous for market research — looks like agreement but isn't)
- `narrative_gap` is shrinking → agents are becoming more honest over time (trust building)
- `narrative_gap` is growing → polarization/radicalization dynamic

### Stop Conditions

- **True convergence**: Both belief and public convergence exceed threshold → genuine consensus
- **Strategic equilibrium**: Positions stabilize but belief ≠ public → Nash equilibrium (no agent benefits from changing strategy)
- **Polarization lock**: Two+ coalitions stabilize with opposing positions, no movement → deadlock
- **Round cap**: Safety valve

---

## Output Format (Per Round)

```markdown
# Round {N}

## Public Feed
{What an outside observer would see — all public statements}

## Coalition Map
- Alliance A: [VC, AI Platforms, Enterprise] — pushing "transformation is inevitable"
- Alliance B: [Short-seller, Regulatory, Displaced Junior] — pushing "slow down, risks are real"
- Unaligned: [Senior Architect, Mid-career] — hedging

## Actions This Round
- VC AMPLIFIED AI Platforms
- Short-seller COUNTERED VC
- Junior Dev went SILENT
- Senior Architect POSTED (neutral framing)

## Belief Layer (hidden from agents, visible in analysis)
| Agent | Public Position | Actual Belief | Gap |
|---|---|---|---|
| VC | "AI will replace 60% of roles" | "Maybe 30%, but I need the hype" | HIGH |
| Short-seller | "AI tools fail in production" | "They work fine, but the stock is overvalued" | HIGH |
| Junior Dev | "I'm adapting and thriving" | "I'm terrified and job hunting" | MEDIUM |

## Metrics
- Belief convergence: 0.45
- Public convergence: 0.72
- Narrative gap: 0.31
- Coalition stability: 0.85
```

---

## Migration Path from v1

### Phase 1: Add Interests + Split Output
- Add `interests` field to `AgentPersona`
- Change agent prompt to produce BELIEF / PUBLIC / PRIVATE / ACTION sections
- Update `OutputParser` to extract all four sections
- Store all layers separately

### Phase 2: Add Feed Agent
- Implement Feed Agent as new pipeline step between rounds
- Use relationship graph for routing and framing
- Enforce isolation in `build_feed_context()` (the trust boundary)
- Replace current `ContextBuilder` memory slot with feed content

### Phase 3: Add Strategic Dynamics
- Implement action effects (AMPLIFY, COUNTER, COALITION, SILENT)
- Add authority/credibility scoring
- Update convergence detection to measure belief vs. public gap
- Add coalition detection

### Phase 4: Tune & Validate
- Test that agents with opposing interests actually produce opposing positions
- Verify no information leakage across isolation boundaries
- Calibrate authority/credibility decay rates
- Validate that multi-round dynamics produce genuine opinion evolution

---

## Open Questions

1. **How much does the LLM actually maintain strategic deception across rounds?** Can it keep belief ≠ public consistently, or does RLHF pressure collapse them? May need the two-pass architecture (one call for belief update, second call for strategic action given that belief).

2. **How many rounds until equilibrium?** With genuine strategic dynamics, convergence might take 20-30 rounds instead of the meaningless 10 we have now. What's the cost/value tradeoff?

3. **Should crowd agents be strategic?** Current proposal: crowd agents observe and react but don't play the strategy game. They're the "public" that key agents are trying to influence. This keeps cost down and creates a clear principal-agent dynamic.

4. **How to validate simulation quality?** What makes a "good" simulation? Proposal: compare narrative gap patterns against real-world case studies (e.g., crypto hype cycle, where public consensus diverged massively from insider beliefs).

5. **Should the Feed Agent be deterministic?** An LLM-based Feed Agent introduces randomness in curation. Alternative: rule-based feed construction (filter by authority threshold, sort by edge type priority, cap at N items). Loses nuance but gains reproducibility.
