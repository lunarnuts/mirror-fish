---
description: "Run mirrorfish swarm intelligence simulations"
argument-hint: "<subcommand> [options]"
---

Run the mirrorfish CLI tool with the provided arguments. Mirrorfish is an AI agent simulation and lifecycle management tool that runs swarm intelligence simulations.

Available subcommands:

- **run** `[prompt]` — Run a simulation with the given prompt. Accepts a positional prompt or `--prompt`/`-p` option.
- **status** — Show the status of the active simulation.
- **chat** `<agent_name>` — Open an interactive chat with a specific agent.
- **report** — Generate or display the simulation report.
- **inject** `--event <payload>` — Inject an event into the running simulation.

Execute the command by running:

```bash
mirrorfish $ARGUMENTS
```

If no arguments are provided, show the help output:

```bash
mirrorfish --help
```
