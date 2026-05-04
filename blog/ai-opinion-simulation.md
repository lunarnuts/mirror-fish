# We Built an AI-Powered Opinion Dynamics Simulator — Here's What 39 Agents Told Us About the Future of Software Development

*How we used LLM-driven multi-agent simulations to model public discourse on AI coding agents and workforce displacement*

> This project builds on [MiroFish](https://github.com/666ghj/MiroFish) by [@666ghj](https://github.com/666ghj), a multi-agent opinion dynamics framework. We extended the original work with LLM-powered reasoning, event injection, and memory systems.

---

## TL;DR

We built **Mirrorfish**, an open-source Python framework that simulates how opinions form, spread, and converge across diverse populations using LLM-powered agents. Each agent has a unique persona with distinct backgrounds, biases, and communication styles. We ran a 12-round simulation with 39 agents debating whether AI coding agents will displace developers or create new specializations — and the results surprised us.

**Key findings:**
- No consensus emerged (convergence score: 0.16/1.0) — the topic is genuinely polarizing
- Breaking news events injected mid-simulation caused dramatic opinion shifts
- Agents self-organized into predictable archetype clusters (optimists, skeptics, adaptation-focused, displacement-vulnerable)
- The most nuanced positions came from agents who had to reconcile contradictory evidence

---

## The Problem: Understanding Opinion Dynamics at Scale

Public discourse on transformative technologies like AI follows complex patterns. People don't form opinions in isolation — they're influenced by their professional context, personal biases, the information they encounter, and the social dynamics of their communities.

Traditional survey research captures snapshots but misses the *process*. Agent-based modeling captures dynamics but lacks the richness of real human reasoning. We wanted both.

**What if we could simulate a diverse population reasoning through a complex issue in real-time, complete with memory, social influence, and external shocks?**

---

## How Mirrorfish Works

Mirrorfish orchestrates a multi-round deliberation among LLM-powered agents. Here's the architecture:

### 1. Seed Generation
You provide a topic prompt. The system generates a rich scenario document including stakeholder entities, relationships, stakes, and key questions — establishing the simulation universe.

### 2. Population Synthesis
A research agent analyzes the topic domain and generates statistically-grounded archetype distributions. For our simulation:

| Archetype | Population Share | Key Characteristics |
|-----------|-----------------|---------------------|
| Tech Optimists | 35% | Skilled professionals seeing opportunity |
| Displacement Vulnerable | 30% | Workers fearing obsolescence |
| Adaptation Focused | 25% | Mid-career professionals actively reskilling |
| Tech Skeptics | 10% | Experienced workers questioning AI hype |

Each individual agent within these clusters gets a unique, richly-detailed persona — complete with name, job, salary, location, personal history, cognitive biases, and communication style.

### 3. Multi-Round Deliberation
Each round:
- Agents receive the current world state and positions from connected agents (via a social graph)
- They reason about the topic given their persona, biases, and what they've heard
- They produce a position statement, confidence level, and explicit reasoning (including strongest counter-arguments)
- A memory system tracks what each agent has said and heard

### 4. Event Injection
Mid-simulation, we inject breaking news events that force agents to update their positions. In our run, we injected:
- **Round 7:** A fictional catastrophic failure of Microsoft's autonomous Copilot system ($2.3B in damages across 47,000 production systems)
- **Round 9:** A fictional Meta AI breakthrough (discovering and patching a critical kernel vulnerability in 4 hours)

These events test how different archetypes process contradictory information.

### 5. Convergence Detection
The system monitors whether the population is converging toward consensus or fragmenting. Simulations can terminate early on convergence or run to a round cap.

---

## The Simulation: AI Coding Agents and the Future of Software Work

We asked: *"Will AI coding agents fundamentally restructure software developer roles, creating mass displacement or enabling higher-level specializations between 2024-2029?"*

### Population: 39 Agents

- **8 Key Agents** representing major stakeholders (Big Tech, Offshore Dev Companies, Educational Institutions, Enterprise Orgs, Entry-Level Developers, Senior Architects, AI Tool Companies, a tech optimist thought leader)
- **31 Crowd Agents** representing the broader population across all four archetypes

### What Happened

**Rounds 1-6: Initial Positions Form**

Most agents opened at moderate confidence (0.60-0.70) with a "bifurcation thesis" — AI will displace entry-level roles while creating senior specializations. The offshore development companies expressed the most existential concern, while tech optimists framed it as a natural technology cycle.

**Round 7: The Microsoft Disaster Hits**

When we injected the catastrophic failure event, something fascinating happened:
- **Entry-level developers' confidence surged** — they saw validation that human oversight is permanently needed
- **Big Tech doubled down** on systemic risk warnings rather than retreating
- **Offshore companies pivoted** from "we'll adapt" to "this proves the threat is even worse than we thought"
- **Everyone** extended their transformation timelines by 3-5 years

**Rounds 9-12: The Meta Breakthrough Complicates Everything**

The second event — AI demonstrating superhuman capabilities — created genuine cognitive dissonance:
- Agents who had just relaxed their timelines now faced evidence that AI could outperform experts
- The tech optimist leader (Marcus Chen) dropped from 0.80 to 0.40 confidence — the contradiction broke his linear model
- Offshore companies shifted to describing their situation as an "extinction-level event"
- The most sophisticated responses came from agents who could hold both truths simultaneously

### Final State: No Consensus

**Convergence Score: 0.16** (far below the 0.35 threshold)

The simulation ended at the round cap with 38 distinct position clusters. This isn't a failure — it's a finding. The topic is genuinely too complex and stakes-dependent for a population this diverse to converge.

---

## What We Learned

### 1. Archetypes Are Predictive but Not Deterministic

Tech optimists remained optimistic and displacement-vulnerable agents remained concerned — but *how* they expressed these positions evolved significantly. The adaptation-focused cluster showed the most sophisticated reasoning by round 12, having been forced to integrate contradictory evidence.

### 2. Event Injection Reveals Reasoning Quality

The agents that produced the most insightful analysis were those forced to reconcile the Microsoft disaster (proving AI is dangerous) with the Meta breakthrough (proving AI is superhuman). This "stress test" separated shallow reasoning from genuine engagement with complexity.

### 3. Social Graph Structure Matters

Agents connected to more diverse viewpoints produced more nuanced positions. The offshore development companies, connected primarily to other threatened entities, developed increasingly extreme positions — an echo chamber effect.

### 4. Confidence Tracks With Worldview Stability

Agents whose mental models could accommodate new information maintained or increased confidence. Those whose frameworks were challenged (like Marcus Chen) showed appropriate uncertainty — dropping confidence when the evidence complicated their thesis.

---

## Technical Highlights

- **Built with:** Python 3.12, Pydantic, Click, Rich
- **LLM Backend:** Anthropic Claude (claude-sonnet-4-20250514) with OpenAI support
- **Concurrency:** Async orchestration with configurable parallelism
- **Memory:** Per-agent memory windows tracking positions heard and stated
- **Cost:** ~$8-15 for a full 12-round, 39-agent simulation on Claude Sonnet
- **Runtime:** ~45 minutes with max_concurrency=5

---

## Try It Yourself

Mirrorfish is open source. Run your own opinion dynamics simulations:

```bash
pip install mirrorfish[providers]

# Set your API key
export ANTHROPIC_API_KEY="your-key-here"

# Run a simulation
mirrorfish run "Will remote work become the permanent default for knowledge workers?"
```

Customize agent counts, round caps, convergence thresholds, and event injection timing. Use the mock provider for development without API costs.

**GitHub:** [github.com/lunarnuts/mirror-fish](https://github.com/lunarnuts/mirror-fish)

---

## What's Next

We're exploring:
- **Coalition detection** — identifying when agents form stable alliance clusters
- **Credibility scoring** — tracking which agents gain influence through consistent, well-reasoned positions
- **Cross-topic memory** — agents that remember positions from previous simulations
- **Real-time event feeds** — connecting to live news APIs for dynamic event injection

---

## Why This Matters

Opinion dynamics simulations aren't just academic exercises. They have applications in:

- **Policy analysis** — How might a population respond to proposed regulations?
- **Market research** — What positions will different customer segments take on a new product category?
- **Risk assessment** — How fragile is consensus on a given topic? What events could shatter it?
- **Education** — Demonstrating how cognitive biases, social influence, and information asymmetry shape public discourse

The combination of LLM reasoning with agent-based modeling creates something new: populations that can *think* rather than just follow rules. Mirrorfish makes this accessible.

---

*Built on [MiroFish](https://github.com/666ghj/MiroFish) by [@666ghj](https://github.com/666ghj). Contributions welcome on [GitHub](https://github.com/lunarnuts/mirror-fish).*

*Tags: #AI #AgentBasedModeling #LLM #OpinionDynamics #MultiAgentSimulation #Python #OpenSource*
