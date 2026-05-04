# Mirrorfish

**AI-powered opinion dynamics simulation framework**

> Inspired by and built upon [MiroFish](https://github.com/666ghj/MiroFish) by [@666ghj](https://github.com/666ghj) — the original multi-agent opinion dynamics simulation framework.

Mirrorfish simulates how opinions form, spread, and converge across diverse populations using LLM-powered agents. Each agent has a unique persona with distinct backgrounds, cognitive biases, and communication styles. They deliberate across multiple rounds, influenced by social connections and external events.

## Features

- **Rich persona generation** — Statistically-grounded agent populations with detailed backstories, traits, and cognitive biases
- **Multi-round deliberation** — Agents reason, respond to peers, and update positions over configurable rounds
- **Social graph dynamics** — Influence flows through a generated relationship network
- **Event injection** — Inject breaking news mid-simulation to stress-test opinion stability
- **Memory system** — Per-agent memory tracking positions heard and stated
- **Convergence detection** — Automatic stop when population reaches consensus threshold
- **Cost estimation** — Pre-simulation cost projections with optional dry-run calibration
- **Multiple LLM providers** — Claude (Anthropic), OpenAI, and a mock provider for testing
- **Async orchestration** — Concurrent agent processing with configurable parallelism
- **Background daemon** — Run simulations as a background process with live streaming

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/lunarnuts/mirror-fish.git
cd mirrorfish

# Install with provider dependencies
pip install -e ".[all]"
```

### Run Your First Simulation

```bash
# Set your LLM API key (see docs/user-guide.md for details)
export ANTHROPIC_API_KEY="your-key-here"

# Run a simulation
mirrorfish run "Will remote work become the permanent default for knowledge workers?"

# Or use the mock provider (no API key needed — great for testing)
mirrorfish run --provider mock "Any topic you want to test"
```

### Monitor Progress

```bash
# Stream live simulation events
mirrorfish status

# Show last 20 events
mirrorfish status --tail 20
```

## How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Seed Agent │────▶│Research Agent│────▶│Persona Generator│
│  (topic →   │     │ (demographics│     │ (creates agents  │
│   scenario) │     │  & archetypes│     │  with personas)  │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
                    ┌──────────────────────────────▼────────┐
                    │         Simulation Engine              │
                    │  ┌─────────┐  ┌────────┐  ┌────────┐ │
                    │  │ Rounds  │  │ Memory │  │ Events │ │
                    │  │ Manager │  │ Store  │  │Injector│ │
                    │  └─────────┘  └────────┘  └────────┘ │
                    │         ↓ convergence check ↓         │
                    └──────────────────────────────┬────────┘
                                                   │
                    ┌──────────────────────────────▼────────┐
                    │           Report Generator            │
                    │  (markdown + HTML analysis report)    │
                    └──────────────────────────────────────┘
```

1. **Seed Generation** — Your prompt is expanded into a full scenario with entities, relationships, and stakes
2. **Research & Distribution** — The system researches the domain to create realistic population distributions
3. **Persona Generation** — Detailed agent personas are created based on archetype distributions
4. **Simulation Rounds** — Agents deliberate, influenced by their social graph and memory
5. **Event Injection** — Breaking events are introduced at configured rounds to test opinion stability
6. **Convergence/Report** — Simulation ends on consensus or round cap; a report is generated

## Configuration

Key parameters in `SimulationConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `provider` | `claude` | LLM provider (`claude`, `openai`, `mock`) |
| `model` | `claude-sonnet-4-20250514` | Model to use |
| `max_rounds` | `10` | Maximum simulation rounds |
| `key_agent_count` | `5` | Number of key stakeholder agents |
| `crowd_agent_count` | `10` | Number of crowd agents |
| `convergence_threshold` | `0.35` | Score at which simulation stops early |
| `max_concurrency` | `5` | Parallel LLM requests |
| `token_budget` | `16000` | Max tokens per agent per round |

## CLI Commands

```bash
mirrorfish run <prompt>         # Run a new simulation
mirrorfish status               # Monitor running simulation
mirrorfish report               # Generate analysis report from completed simulation
```

## Project Structure

```
mirrorfish/
├── cli.py              # CLI entrypoint (Click)
├── config.py           # SimulationConfig (Pydantic)
├── models.py           # Core domain models
├── engine/             # Async work queue and orchestration
├── lifecycle/          # Daemon, cost estimator, streaming
├── memory/             # Per-agent memory store
├── pipeline/           # Seed, research, persona generation, events
├── prompts/            # LLM prompt templates
├── providers/          # LLM provider abstraction (Claude, OpenAI, Mock)
└── report/             # Report generation (Markdown + HTML)
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with verbose output
pytest -v

# Run a specific test
pytest tests/test_engine.py -v
```

## Cost Estimates

Approximate costs per simulation (Claude Sonnet):

| Configuration | Estimated Cost | Runtime |
|--------------|----------------|---------|
| 5 key + 10 crowd, 10 rounds | ~$3-5 | ~20 min |
| 8 key + 32 crowd, 12 rounds | ~$8-15 | ~45 min |
| 15 key + 50 crowd, 15 rounds | ~$20-35 | ~90 min |

Use `--dry-run` for a calibrated estimate before committing, or `--provider mock` for free testing.

## Documentation

- [User Guide](docs/user-guide.md) — Setting up providers, running simulations, customization
- [Architecture](architecture/v2-architecture.md) — System design and component overview
- [Blog Post](blog/ai-opinion-simulation.md) — Writeup of our simulation results

## Credits

Based on [MiroFish](https://github.com/666ghj/MiroFish) by [@666ghj](https://github.com/666ghj).

## License

MIT
