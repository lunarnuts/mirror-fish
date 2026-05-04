# User Guide

## Setting Up LLM Providers

Mirrorfish supports multiple LLM providers. You need at least one configured to run real simulations.

### Anthropic Claude (Recommended)

Claude is the default provider and produces the highest-quality agent reasoning.

**1. Get an API key:**
- Sign up at [console.anthropic.com](https://console.anthropic.com)
- Navigate to API Keys and create a new key
- Copy the key (starts with `sk-ant-...`)

**2. Set the environment variable:**

```bash
# Add to your shell profile (~/.zshrc, ~/.bashrc, etc.)
export ANTHROPIC_API_KEY="sk-ant-your-key-here"
```

**3. Run with Claude:**

```bash
mirrorfish run "Your simulation topic"
# or explicitly:
mirrorfish run --provider claude "Your simulation topic"
```

**Supported models:**
- `claude-sonnet-4-20250514` (default — best balance of quality and cost)
- `claude-opus-4-20250514` (highest quality, ~5x cost)
- `claude-haiku-3-20250307` (fastest/cheapest, lower reasoning quality)

### OpenAI

**1. Get an API key:**
- Sign up at [platform.openai.com](https://platform.openai.com)
- Navigate to API Keys and create a new key
- Copy the key (starts with `sk-...`)

**2. Set the environment variable:**

```bash
export OPENAI_API_KEY="sk-your-key-here"
```

**3. Run with OpenAI:**

```bash
mirrorfish run --provider openai "Your simulation topic"
```

**Supported models:**
- `gpt-4o-mini` (default — good balance)
- `gpt-4o` (higher quality)
- `gpt-4-turbo` (alternative)

### Mock Provider (No API Key Required)

The mock provider generates synthetic responses without calling any external API. Useful for:
- Testing the pipeline end-to-end
- Developing new features
- CI/CD environments

```bash
mirrorfish run --provider mock "Any topic"
```

### Brave Search (Optional)

The research agent can use Brave Search for grounding persona distributions in real data. Without it, the research agent uses the LLM's knowledge.

```bash
export BRAVE_API_KEY="your-brave-api-key"
```

Get a key at [brave.com/search/api](https://brave.com/search/api/) (free tier: 2000 queries/month).

---

## Running Simulations

### Basic Usage

```bash
mirrorfish run "Will AI replace most creative jobs within 10 years?"
```

This will:
1. Generate a seed scenario document
2. Research population distributions
3. Create agent personas
4. Show a cost estimate and ask for confirmation
5. Launch the simulation as a background daemon
6. Print the output directory path

### Command Options

```bash
mirrorfish run [OPTIONS] <PROMPT>

Options:
  --provider TEXT       LLM provider: claude, openai, mock
  --output-dir TEXT     Output directory (default: ./simulation_output)
  --foreground         Run inline instead of as background daemon
  --skip-confirm       Skip cost confirmation prompt
  --dry-run            Run one calibration round for refined cost estimate
```

### Running in Foreground

For development or when you want to see output in real-time:

```bash
mirrorfish run --foreground "Your topic"
```

### Dry Run (Cost Calibration)

Get a refined cost estimate before committing:

```bash
mirrorfish run --dry-run "Your topic"
```

This runs a single calibration round with real API calls, then gives you actual token usage data for a more accurate projection.

### Monitoring

```bash
# Stream live events from running simulation
mirrorfish status

# Show last N events
mirrorfish status --tail 20

# Check a specific output directory
mirrorfish status --output-dir ./my-simulation
```

---

## Understanding Output

After a simulation completes, the output directory contains:

```
simulation_output/
├── seed.md                    # Generated scenario document
├── distribution-params.md     # Population archetype distributions
├── crowd-archetypes.md        # Detailed persona descriptions
├── relationship-graph.md      # Agent social connections
├── report.md                  # Final analysis report (Markdown)
├── report.html                # Final analysis report (HTML)
├── personas/                  # Individual persona files
├── rounds/                    # Per-round deliberation logs
│   ├── round-001.md
│   ├── round-002.md
│   └── ...
└── memory/                    # Per-agent memory traces
    ├── agent-id/
    │   ├── round_001.json
    │   └── ...
    └── ...
```

### Key Files

- **seed.md** — The full scenario generated from your prompt. Includes entities, relationships, stakes, and key questions.
- **report.md** — Executive summary with convergence scores, opinion distributions, and divergence timeline.
- **rounds/round-NNN.md** — What each agent said in each round, including reasoning and counter-arguments.
- **memory/** — Raw memory traces showing what each agent heard and remembered.

---

## Customization

### Adjusting Population Size

For quick experiments:
```python
from mirrorfish.config import SimulationConfig

config = SimulationConfig(
    key_agent_count=3,
    crowd_agent_count=5,
    max_rounds=5,
)
```

For deep simulations:
```python
config = SimulationConfig(
    key_agent_count=10,
    crowd_agent_count=50,
    max_rounds=15,
    max_concurrency=10,  # More parallel requests
)
```

### Event Injection

Configure which rounds receive breaking news events:

```python
config = SimulationConfig(
    event_rounds=[5, 8],           # Inject events at rounds 5 and 8
    event_stability_threshold=3,   # Rounds before event effects stabilize
)
```

### Convergence Tuning

```python
config = SimulationConfig(
    convergence_threshold=0.5,     # Higher = easier to converge
    convergence_rounds=3,          # Must sustain convergence for N rounds
    min_rounds=5,                  # Minimum rounds before convergence check
)
```

---

## Tips

- **Start with mock** — Use `--provider mock` to verify your setup before spending API credits
- **Use --dry-run** — Get a real cost estimate based on actual token usage
- **Smaller first** — Start with 3 key + 5 crowd agents to iterate on your topic framing
- **Check the seed** — If simulation results seem off, review `seed.md` — the quality of the scenario drives everything downstream
- **Foreground for debugging** — Use `--foreground` to see errors immediately rather than checking daemon logs

---

## Troubleshooting

### "anthropic package not installed"

```bash
pip install mirrorfish[providers]
# or individually:
pip install anthropic
```

### "ANTHROPIC_API_KEY not set"

The Anthropic SDK reads from the environment variable automatically. Make sure it's exported in your current shell:

```bash
echo $ANTHROPIC_API_KEY  # Should print your key
```

### Simulation hangs or is very slow

- Check your `max_concurrency` — too high may trigger rate limits
- Anthropic rate limits vary by tier. If you're on the free tier, use `max_concurrency=2`
- Use `mirrorfish status` to check if the daemon is still running

### Cost is too high

- Reduce `crowd_agent_count` (biggest cost lever)
- Reduce `max_rounds`
- Use a cheaper model: set `model` to `claude-haiku-3-20250307` or use `--provider openai` with `gpt-4o-mini`

### "Provider error" during simulation

Usually a transient API issue. Mirrorfish has built-in retry with exponential backoff (3 retries by default). If it persists, check:
- API key validity
- Account balance/credits
- Provider status pages
