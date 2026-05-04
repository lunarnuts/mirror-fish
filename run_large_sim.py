#!/usr/bin/env python3
"""Run a high-granularity simulation with custom config."""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mirrorfish.config import SimulationConfig
from mirrorfish.lifecycle.daemon import DaemonManager
from mirrorfish.pipeline.persona_gen import PersonaGenerator
from mirrorfish.pipeline.research_agent import ResearchAgent
from mirrorfish.pipeline.web_search import get_search_provider
from mirrorfish.pipeline.seed_agent import SeedAgent
from mirrorfish.providers import get_provider

PROMPT = (
    "When will Bitcoin surpass its current all-time high and reach new price records? "
    "It is May 2026. Bitcoin's previous ATH was approximately $109,000 reached in January 2025. "
    "Consider the current macroeconomic environment, institutional adoption via spot ETFs, "
    "the 2024 halving cycle effects, Federal Reserve monetary policy, regulatory developments, "
    "geopolitical risks, and on-chain metrics. What is the most likely timeline and price target "
    "for Bitcoin to break its ATH — and what conditions could prevent or delay it?"
)

OUTPUT_DIR = "./simulation_output_btc"

config = SimulationConfig(
    provider="claude",
    model="claude-sonnet-4-20250514",
    key_agent_count=12,
    crowd_agent_count=48,
    crowd_batch_size=8,
    max_rounds=30,
    max_concurrency=10,
    event_rounds=[7, 14, 21, 27],
    event_stability_threshold=4,
    convergence_threshold=0.35,
    convergence_rounds=3,
    memory_window_size=7,
    token_budget=16000,
    output_dir=OUTPUT_DIR,
)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    llm_provider = get_provider(config)
    search_provider = get_search_provider(llm_provider)

    # Stage 1: Seed
    print(f"[1/4] Generating seed document...", flush=True)
    seed_agent = SeedAgent(llm_provider, config)
    seed_doc = asyncio.run(seed_agent.generate_from_prompt(PROMPT))
    print(f"  → {OUTPUT_DIR}/seed.md", flush=True)

    # Stage 2: Research
    print(f"[2/4] Running research agent...", flush=True)
    research_agent = ResearchAgent(llm_provider, search_provider, config)
    dist_params = asyncio.run(research_agent.research_location(seed_doc))
    print(f"  → {OUTPUT_DIR}/distribution-params.md", flush=True)

    # Stage 3: Persona generation
    print(f"[3/4] Generating personas (8 key + 32 crowd = 40 agents)...", flush=True)
    persona_gen = PersonaGenerator(llm_provider, config)
    persona_result = asyncio.run(persona_gen.generate(seed_doc, dist_params))
    persona_gen.write_output(persona_result, OUTPUT_DIR)
    # Build personas dict
    personas = {}
    for p in persona_result.key_personas:
        personas[p.id] = p
    for p in persona_result.crowd_personas:
        personas[p.id] = p
    print(f"  → {OUTPUT_DIR}/personas/ ({len(personas)} agents total)", flush=True)

    # Stage 4: Serialize and run daemon in foreground
    print(f"[4/4] Starting deliberation ({config.max_rounds} rounds, {len(personas)} agents, {len(config.event_rounds)} events)...", flush=True)
    print(f"  Config: concurrency={config.max_concurrency}, batch_size={config.crowd_batch_size}", flush=True)
    print(f"  Events at rounds: {config.event_rounds}", flush=True)
    print(flush=True)
    
    import json as _json
    from pathlib import Path
    from mirrorfish.lifecycle.daemon import _daemon_main

    config_path = Path(OUTPUT_DIR) / ".daemon_config.json"
    personas_path = Path(OUTPUT_DIR) / ".daemon_personas.json"

    config_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    personas_dict = {k: v.model_dump(mode="json") for k, v in personas.items()}
    personas_path.write_text(_json.dumps(personas_dict, indent=2), encoding="utf-8")

    # Serialize relationship graph
    if persona_result.graph is not None:
        graph_path = Path(OUTPUT_DIR) / ".daemon_graph.json"
        graph_path.write_text(
            _json.dumps(persona_result.graph.to_dict(), indent=2), encoding="utf-8"
        )

    asyncio.run(_daemon_main(str(config_path), str(personas_path)))
    
    print(f"\n✓ Simulation complete → {OUTPUT_DIR}/", flush=True)


if __name__ == "__main__":
    main()
