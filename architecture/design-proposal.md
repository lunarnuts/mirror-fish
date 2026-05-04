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

---

## Multi-Disciplinary Review

### Psychology: What's Missing About How Humans Actually Think

**What the proposal gets right:**
- Cognitive biases on personas (anchoring, loss aversion, confirmation bias)
- The belief/public split maps to cognitive dissonance theory (Festinger, 1957) — people experience discomfort when their private beliefs contradict their public behavior

**What it's missing:**

1. **Cognitive load & bounded rationality (Simon, 1955)**
   Agents currently have perfect information processing — they read their entire feed and reason perfectly about strategy. Real humans have limited attention. An agent should have an *attention budget* — they can only deeply process 2-3 items from their feed per round. The rest gets skimmed or ignored based on salience (threat > novelty > ally > neutral).

2. **Motivated reasoning (Kunda, 1990)**
   The proposal separates belief from public statement, but treats belief updating as rational. In reality, people don't just *strategically lie* — they *actually believe* things that serve their interests. A VC doesn't just publicly push "AI is inevitable" while privately knowing better — over time, their private belief genuinely shifts because they selectively weight evidence that confirms their position. The belief layer shouldn't be a rational Bayesian updater; it should be *biased toward the agent's interests*.

   ```
   belief_update = f(evidence, prior_belief, interests_alignment)
   
   NOT just: belief_update = f(evidence, prior_belief)
   ```

3. **Identity-protective cognition (Kahan, 2012)**
   People reject factual information that threatens their group identity. A senior architect won't just *strategically* dismiss AI capability data — they'll genuinely perceive it as less credible because accepting it threatens their professional identity. The credibility of information should be filtered through identity before it reaches the belief layer.

4. **Emotional contagion (Hatfield et al., 1993)**
   The proposal models only rational/strategic behavior. Real opinion dynamics include emotional cascades — fear spreads, excitement spreads, outrage spreads. If a displaced junior dev posts something emotionally charged ("I can't feed my family"), it doesn't just carry informational weight — it carries *emotional* weight that bypasses rational processing for some agents.

5. **Commitment & consistency (Cialdini, 1984)**
   Once someone takes a public position, they become psychologically committed to it — not just strategically (reputation), but internally. The act of publicly stating X makes you *believe* X more strongly. This means: public statements should feed back into belief updates, creating lock-in over time. Agents who go public early get trapped by their own positions.

**Proposed addition — Psychological Parameters:**

```python
class CognitiveProfile(BaseModel):
    attention_budget: int         # Max items deeply processed per round (2-5)
    motivated_reasoning: float   # 0.0 = purely rational, 1.0 = fully interest-driven belief updating
    identity_threat_sensitivity: float  # How much they reject identity-threatening info
    emotional_susceptibility: float     # How much emotional content bypasses rational processing
    commitment_escalation: float        # How much public positions lock in beliefs
```

---

### Political Science: Power Dynamics & Institutional Behavior

**What the proposal gets right:**
- Authority hierarchies (institutional > expert > financial > individual)
- Coalition formation as a strategic action
- The `regulates` and `employs` edges constraining speech

**What it's missing:**

1. **Overton Window (Mackinlay, 1990s)**
   There's a range of "acceptable" positions in any public discourse. Agents don't just have credibility constraints — there's a *collective* constraint on what positions are even considered serious. The Overton Window shifts over time as agents push boundaries. A position that's radical in Round 1 might become mainstream by Round 8 if enough high-authority agents repeat it.

   Currently: each agent has an independent image envelope.
   Needed: a *shared* discourse space where the range of "acceptable" positions shifts collectively.

   ```python
   class OvertonWindow(BaseModel):
       current_center: str         # The "mainstream" position
       acceptable_range: float     # How far you can deviate without credibility penalty
       shift_velocity: float       # How fast the window is moving
       shift_direction: str        # Which way the mainstream is drifting
   ```

2. **Manufactured consent (Chomsky/Herman, 1988)**
   The Feed Agent models algorithmic curation, but real discourse is also shaped by *agenda setting* — who gets to define what questions are being asked. Currently all agents respond to the same seed questions. In reality, part of the power game is reframing the question entirely. A VC doesn't just answer "will AI replace developers?" — they reframe it as "how fast will AI *empower* developers?" Controlling the frame is more powerful than winning the argument.

3. **Pluralistic ignorance (Allport, 1924)**
   A situation where the majority privately disagrees with a norm but assumes everyone else agrees, so no one speaks up. This is *exactly* the manufactured consensus your v1 produces by accident. In v2, it should be a detectable emergent phenomenon: belief_convergence LOW + public_convergence HIGH + agents reporting "everyone seems to agree" in their reasoning = pluralistic ignorance detected.

4. **Institutional vs. individual agency**
   The proposal treats "Enterprise Technology Organizations" as a single agent. But institutions don't have unified interests — they have *internal factions*. The CTO wants one thing, the CFO wants another, the board wants a third. An institution's public position is already a compromise of internal politics. This could be modeled by giving institutional agents *higher internal contradiction* and *slower position changes* (bureaucratic inertia).

5. **Legitimacy & source credibility are context-dependent**
   Authority shouldn't be a fixed score. A VC has high authority when discussing market dynamics but LOW authority when discussing engineering quality. A junior dev has low authority on market trends but HIGH authority on lived experience of displacement. Authority should be *topic-segmented*.

---

### Behavioral Economics & Statistics: How Groups Actually Converge

**What the proposal gets right:**
- Interests driving behavior (incentive-compatible mechanism design)
- Measuring belief vs. public gaps (revealed preference theory)

**What it's missing:**

1. **Herding behavior (Banerjee, 1992; Bikhchandani et al., 1992)**
   Information cascades occur when agents rationally ignore their own private information and follow the crowd. This happens when: (a) early movers establish a pattern, (b) subsequent agents assume those early movers had good reasons, (c) the cascade becomes self-reinforcing. The current design should model this explicitly:

   - If 3+ agents publicly take the same position in early rounds → later agents should weight that social proof heavily
   - The cascade can be *wrong* — it doesn't require truth, just early momentum
   - A single high-credibility defection can break the cascade (this is when short-sellers win)

2. **Loss aversion asymmetry (Kahneman & Tversky, 1979)**
   Losses loom larger than gains (~2.5x). An agent threatened with job loss (junior dev) will fight much harder than an agent who merely stands to gain profit (VC). The utility function should weight threats more heavily than opportunities:

   ```
   utility = payoff_weight * P(desired_outcome) - threat_weight * P(threatening_outcome)
   where threat_weight ≈ 2.5 * payoff_weight
   ```

3. **Status quo bias & anchoring**
   The first few rounds establish an anchor. Whatever position emerges early becomes the "default" that all subsequent rounds compare against. Changing away from the anchor requires *disproportionate* evidence. This means: Round 1-2 dynamics are disproportionately important. Whoever sets the frame first has a lasting advantage.

4. **Preference falsification (Kuran, 1995)**
   People systematically misrepresent their preferences under social pressure. The narrative gap metric captures this, but the dynamics are specific: preference falsification is *stable* until a tipping point, then collapses suddenly (revolution dynamics). One agent defecting from manufactured consensus can trigger a cascade of "actually, I never believed that either" — this is how bubbles pop.

   This means convergence isn't always gradual. The simulation should support **phase transitions** — long periods of stability followed by sudden realignment.

5. **Dunbar layers for trust (Dunbar, 1992)**
   Not all allies are equal. Humans maintain ~5 intimate contacts, ~15 close friends, ~50 acquaintances, ~150 recognized relationships. Private messaging should have tiers:
   - Inner circle (2-3 agents): shares true beliefs
   - Trusted allies (5-8): shares strategic assessments
   - Acquaintances: public only

---

### Game Theory: Strategic Interaction Formalization

**What the proposal gets right:**
- Material interests as utility functions
- Actions as strategy choices
- Nash equilibrium as a stop condition
- Coalition formation dynamics

**What it's missing:**

1. **Signaling games (Spence, 1973)**
   Public statements are not just communication — they're *signals*. A costly signal (one that would hurt the agent if false) is more credible than cheap talk. Currently all public statements are equally "cheap." The system needs a way to differentiate:
   
   - **Cheap talk**: "I believe AI is the future" (costs nothing to say)
   - **Costly signal**: "I'm putting $500M into AI coding startups" (real commitment)
   - **Burning money**: "I'll resign if AI doesn't deliver 50% cost reduction by 2027" (career at stake)

   Agents who make costly signals should see larger credibility gains. Agents who make only cheap talk should be discounted over time.

2. **Repeated game dynamics (Axelrod, 1984)**
   In one-shot games, defection is rational. In repeated games, cooperation emerges. The simulation is a repeated game — agents interact across many rounds. This means:
   - Reputation matters (already modeled)
   - Tit-for-tat strategies emerge: "I'll counter you because you countered me last round"
   - Forgiveness matters: agents who never forgive create permanent feuds that reduce information flow
   
   The action history should be visible: "This agent has COUNTERED you 3 of the last 4 rounds."

3. **Mechanism design perspective**
   The simulation itself is a mechanism. The *rules* of the game (what actions are available, what information flows where) determine the equilibrium. This means the simulation designer (mirrorfish operator) can *tune* the mechanism to study different dynamics:
   - What happens if we add a "leak" action (expose someone's private message publicly)?
   - What happens if authority degrades faster?
   - What happens if there's a "fact check" mechanism that penalizes demonstrably false claims?

   The action space should be *configurable*, not fixed.

4. **Incomplete information games**
   Currently each agent knows their own utility function perfectly. In reality, agents don't know exactly what other agents want. They *infer* it from behavior. An agent seeing another agent AMPLIFY VC posts 3 rounds in a row should update: "they're probably aligned with VC interests, even if they claim neutrality." This inference should be explicit in agent reasoning.

5. **Evolutionary stable strategies (Maynard Smith, 1982)**
   Over many rounds, certain strategies survive and others go extinct. If "aggressive advocate" consistently wins (gains credibility, shifts consensus), more agents should adopt it. If "subtle influencer" never succeeds, agents should abandon it. The `strategic_style` shouldn't be fixed — it should *adapt* based on what's working.

---

### Evolutionary Biology: Selection Pressures on Ideas

**What the proposal gets right:**
- Competition between positions (memetic competition)
- Fitness determined by adoption (coalition size, amplification)

**What it's missing:**

1. **Memetic fitness landscapes (Dawkins, 1976; Dennett, 1995)**
   Ideas don't survive because they're true — they survive because they're *replicable*. Simple, emotionally resonant messages spread faster than nuanced accurate ones. "AI will replace 60% of devs" spreads faster than "AI will restructure roles in context-dependent ways over a 5-7 year timeline." The simulation should track *meme fitness* — how easily a position gets repeated/amplified:

   ```python
   class MemeticFitness(BaseModel):
       simplicity: float       # Shorter, punchier = more spreadable
       emotional_valence: float # Fear and hope spread faster than nuance
       novelty: float          # New framing > repeated framing
       tribal_signal: float    # "This is what our group believes" = high spread within group
   ```

2. **Red Queen dynamics (Van Valen, 1973)**
   In co-evolutionary arms races, you have to keep running just to stay in place. Applied to opinion dynamics: as one coalition's narrative gains dominance, the opposing coalition must *escalate* or become irrelevant. This creates a natural radicalization dynamic — positions get more extreme over time not because beliefs change, but because the competitive pressure demands differentiation.

3. **Parasitic strategies**
   Some agents succeed not by advocating their own position but by *hijacking* others' credibility. A short-seller doesn't build authority from scratch — they parasitize a respected researcher's legitimate concerns, amplify them selectively, and ride the resulting doubt. The action space should include `REFRAME {agent_id}` — publicly reinterpreting another agent's statement to serve your interests.

4. **Ecological niches**
   In a healthy ecosystem, different strategies coexist because they exploit different niches. Applied here: "aggressive advocate" works in the attention economy, "subtle influencer" works in private channels, "coalition builder" works in institutional contexts. The simulation should support multiple viable strategies simultaneously rather than converging on one dominant approach.

5. **Punctuated equilibrium (Gould & Eldredge, 1972)**
   Long periods of stasis punctuated by rapid change. This maps to the phase transition point from behavioral economics. The simulation should naturally produce: stable → disruption event → rapid realignment → new stable state. External event injection (already in proposal) triggers these transitions, but they should also emerge *endogenously* from accumulated private dissent reaching a tipping point.

---

### Physical/Complex Systems Science: Emergence & Network Effects

**What the proposal gets right:**
- Network topology (relationship graph) driving information flow
- Emergent phenomena from local interactions (convergence)

**What it's missing:**

1. **Phase transitions & critical mass (Granovetter, 1978)**
   Granovetter's threshold model: each agent has a threshold — "I'll switch my public position if X% of the group has already switched." This creates non-linear dynamics where nothing happens for many rounds, then suddenly everyone flips. The model:

   ```python
   class ThresholdBehavior(BaseModel):
       public_switch_threshold: float  # % of group that must switch before I do (0.0-1.0)
       cascade_susceptibility: float   # How easily I'm swept up in rapid change
   ```

   Some agents are "early movers" (low threshold, 10-20%), some are "followers" (50-60%), some are "holdouts" (80%+). The distribution of thresholds determines whether a cascade happens at all.

2. **Network topology effects (Watts & Strogatz, 1998)**
   The current graph is relatively dense (29 edges, 15 nodes). In real social networks:
   - **Weak ties** (Granovetter, 1973) are more important for information spread than strong ties
   - **Structural holes** (Burt, 1992) — agents bridging two disconnected clusters have disproportionate influence
   - **Small world** properties mean information reaches everyone in few hops, but is *framed differently* at each hop

   The Feed Agent should account for network position: a bridge node gets conflicting signals from both clusters and becomes a key swing vote.

3. **Feedback loops and reinforcement**
   Currently the proposal has linear causality: feed → belief → action → feed. But real systems have:
   - **Positive feedback**: Success breeds success (high credibility → more amplification → higher credibility)
   - **Negative feedback**: Overextension triggers correction (too-extreme positions → credibility loss → forced moderation)
   - **Delayed feedback**: Actions in Round 3 might only show effects in Round 7 (regulatory response to industry behavior)

4. **Entropy & information decay**
   Old statements should lose salience. A powerful argument from Round 2 shouldn't carry the same weight in Round 8 unless it's been *re-amplified*. Information decays naturally; maintaining a narrative requires *continuous energy input* (repeated posting, amplification). Agents who go SILENT for several rounds should see their influence fade.

5. **Attractor states**
   Complex systems tend toward attractor states — stable configurations that the system returns to after perturbation. The simulation should identify these: after an external event disrupts the equilibrium, does the system return to the prior state (resilient consensus) or settle into a new attractor (paradigm shift)? This is the most valuable output for market research — identifying which equilibria are robust vs. fragile.

---

## Synthesis: Integrated Framework

Combining all disciplines, the enhanced agent model looks like:

```python
class EnhancedAgent(BaseModel):
    # Identity (static)
    persona: AgentPersona
    interests: AgentInterests
    cognitive_profile: CognitiveProfile
    
    # State (dynamic, per-round)
    belief: str                    # Internal — never shared
    public_position: str           # Strategic — on the feed
    credibility: CredibilityScore
    commitment_level: float        # How locked-in to current public position
    attention_budget_remaining: int
    
    # Behavioral parameters
    switch_threshold: float        # Granovetter threshold for position change
    loss_aversion_multiplier: float  # Threats weighted 2-2.5x vs opportunities
    motivated_reasoning_strength: float  # How much interests bias belief updating
    
    # History
    position_history: list[str]    # For consistency tracking
    action_history: list[str]      # For repeated-game dynamics
    credibility_trend: list[float] # Rising or falling?
```

### Per-Round Decision Flow (Internal to Each Agent)

```
1. ATTENTION FILTER
   - From feed, select top N items by: threat > authority > novelty > ally
   - Everything else is background noise (acknowledged but not deeply processed)

2. BELIEF UPDATE (biased)
   - Process selected items through motivated reasoning filter
   - Evidence supporting interests → weighted UP
   - Evidence threatening interests → weighted DOWN (unless overwhelming)
   - High-authority sources → harder to dismiss regardless of alignment
   - Commitment escalation: own prior public position reinforces current belief

3. STRATEGIC ASSESSMENT
   - Given updated beliefs and interests, what public position maximizes utility?
   - Factor in: credibility budget, image envelope, Overton window constraints
   - Assess: who am I competing with? What did they say? What would counter them?
   - Repeated-game consideration: how have they treated me historically?

4. ACTION SELECTION
   - Choose action (POST, AMPLIFY, COUNTER, COALITION, SILENT, REFRAME)
   - Choose costly vs. cheap signal based on stakes this round
   - Consider threshold dynamics: am I near my switch point?

5. OUTPUT GENERATION
   - BELIEF: honest-but-biased internal state
   - PUBLIC: strategically crafted position (within image envelope)
   - PRIVATE: candid assessment for allies
   - ACTION: chosen move
```

### Simulation-Level Metrics to Track

| Metric | What it reveals | Discipline source |
|---|---|---|
| Belief convergence | Actual agreement forming | Statistics |
| Public convergence | Manufactured or real consensus | Political science |
| Narrative gap | Preference falsification level | Behavioral economics |
| Coalition stability | Alliance durability | Game theory |
| Overton window position | What's "acceptable" to say | Political science |
| Cascade potential | How close to phase transition | Physics / Granovetter |
| Meme fitness rankings | Which framings are winning | Evolutionary biology |
| Information entropy | How much genuine diversity of thought remains | Information theory |
| Credibility Gini coefficient | How concentrated is authority/influence | Economics |
| Action strategy distribution | What strategies are dominating | Evolutionary game theory |

### External Events as Perturbation Tests

Inject events mid-simulation to test equilibrium robustness:

| Event type | Tests for | Example |
|---|---|---|
| Black swan (contradicts consensus) | Cascade fragility | "Major AI coding platform has catastrophic production failure" |
| Authority shock (key agent discredited) | Coalition resilience | "Leading VC firm revealed to have fabricated ROI metrics" |
| New entrant (unknown authority) | Overton Window flexibility | "Anonymous whistleblower publishes internal company data" |
| Regulatory action | Institutional constraint effects | "EU mandates AI impact assessments for workforce changes" |
| Preference revelation | Pluralistic ignorance detection | "Anonymous survey reveals 60% of supporters privately disagree" |

---

## Open Questions (Revised)

1. **Can LLMs maintain motivated reasoning consistently?** The model requires agents to *genuinely update beliefs in biased ways* — not just strategically lie. This is harder to prompt because RLHF pushes toward "here's the balanced view." May need explicit framing: "Given your loss aversion and your identity as X, how do you *actually perceive* this evidence?"

2. **How many parameters are too many?** Adding cognitive profiles, thresholds, loss aversion multipliers, etc. creates a complex configuration space. Should these be auto-generated from persona backgrounds, or manually tuned per scenario?

3. **Validation against real-world cases.** The framework predicts specific dynamics (herding, phase transitions, preference falsification). These can be validated against documented cases:
   - 2021-22 crypto hype cycle (public consensus → sudden collapse)
   - COVID vaccine discourse (manufactured consensus vs. private hesitancy)
   - AI hype 2023-2025 (VC narrative vs. practitioner experience)
   
   Can the simulation reproduce known dynamics when initialized with equivalent agent profiles?

4. **Computational cost of per-agent cognitive models.** The full decision flow (5 steps) might require 2-3 LLM calls per agent per round (attention filtering, belief update, strategic output). At 15 agents × 3 calls × 20 rounds = 900 calls. Is this tractable?

5. **Emergent vs. prescribed dynamics.** Should herding, cascades, and phase transitions be *emergent* from agent parameters? Or should the system *detect and label* them post-hoc? Emergent is more scientifically valid but harder to guarantee. Prescribed is reliable but potentially circular (you get what you coded for).

