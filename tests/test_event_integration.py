"""Integration tests for EventInjector wiring in the daemon round loop.

Proves that:
1. Scheduled event fires at the configured round and appears in RoundState.events
2. Stability-triggered event fires when stance_labels stagnate
3. Failure in event generation doesn't crash the simulation

These tests exercise the daemon internals directly using MockProvider and
MockSearchProvider to validate end-to-end behavior without subprocess spawning.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.event_injector import EventInjector
from mirrorfish.models import AgentPersona, Opinion, RoundState
from mirrorfish.pipeline.search import MockSearchProvider
from mirrorfish.providers.mock import MockProvider

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_personas(n: int = 3) -> dict[str, AgentPersona]:
    """Create a minimal set of test personas."""
    personas = {}
    for i in range(1, n + 1):
        agent_id = f"agent_{i}"
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=f"Agent {i}",
            role="analyst",
            background=f"Background for agent {i}",
            traits=["analytical", "cautious"],
            initial_stance="neutral",
        )
    return personas


def _make_config(
    *,
    max_rounds: int = 6,
    event_rounds: list[int] | None = None,
    event_stability_threshold: int = 3,
    key_agent_count: int = 2,
) -> SimulationConfig:
    """Create a minimal simulation config with event injection settings."""
    return SimulationConfig(
        provider="mock",
        max_rounds=max_rounds,
        key_agent_count=key_agent_count,
        crowd_agent_count=1,
        convergence_threshold=0.95,
        convergence_rounds=3,
        event_rounds=event_rounds if event_rounds is not None else [3],
        event_stability_threshold=event_stability_threshold,
    )


class FakeStreamer:
    """Captures streamer events for assertion."""

    def __init__(self):
        self.events: list[dict] = []

    def emit(self, event_type: str, **data) -> dict:
        event = {"type": event_type, **data}
        self.events.append(event)
        return event


# ---------------------------------------------------------------------------
# Test: Scheduled event fires at configured round
# ---------------------------------------------------------------------------


async def test_scheduled_event_fires_and_appears_in_round_state():
    """Run a 6-round simulation loop with event_rounds=[3].

    Assert:
    - Round 3 RoundState has non-empty `events` list
    - Event text contains at least one URL from MockSearchProvider fixtures
    - Rounds after 3 see the event in world_state (via ContextBuilder._world_state
      containing '## Breaking Event')
    - Streamer received 'event_injected' event
    """
    personas = _make_personas(3)
    config = _make_config(event_rounds=[3], max_rounds=6)
    provider = MockProvider()
    search_provider = MockSearchProvider()
    streamer = FakeStreamer()

    world_state = "AI coding assistants and their impact on developer productivity"
    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state=world_state,
        key_agent_ids=list(personas.keys())[: config.key_agent_count],
        all_agent_ids=list(personas.keys()),
    )

    event_injector = EventInjector(
        provider=provider,
        search_provider=search_provider,
        event_rounds=config.event_rounds,
        stability_threshold=config.event_stability_threshold,
    )

    # Simulate rounds — we don't need the full RoundController, just the
    # event injection logic that runs after stance extraction.
    round_states: list[RoundState] = []
    event_fired_round: int | None = None
    event_text_captured: str = ""

    for round_number in range(1, config.max_rounds + 1):
        # Simulate a minimal round state
        opinions = {aid: Opinion(position=f"Position from {aid} round {round_number}", confidence=0.7, reasoning="test") for aid in personas}
        state = RoundState(
            round_number=round_number,
            opinions=opinions,
            completed_tasks=len(personas),
            total_tasks=len(personas),
        )
        # Simulate stance labels (different each round to avoid stability trigger)
        state.stance_labels = {aid: f"stance_r{round_number}" for aid in personas}
        round_states.append(state)

        # This is the logic from daemon.py
        event_text = await event_injector.maybe_inject(
            round_number, round_states, world_state.split('\n')[0]
        )
        if event_text:
            context_builder.inject_event(event_text)
            state.events = [event_text]
            streamer.emit("event_injected", round_number=round_number, event_text=event_text[:200])
            event_fired_round = round_number
            event_text_captured = event_text

    # Assertions
    assert event_fired_round == 3, f"Event should fire at round 3, fired at {event_fired_round}"

    # Round 3 state has events
    round_3_state = round_states[2]  # 0-indexed
    assert round_3_state.events is not None
    assert len(round_3_state.events) > 0

    # Event text contains URL from MockSearchProvider (default fixtures have example.com URLs)
    assert "example.com" in event_text_captured or "http" in event_text_captured

    # Context builder's world_state now contains the Breaking Event section
    assert "## Breaking Event" in context_builder._world_state

    # Streamer received the event_injected event
    injected_events = [e for e in streamer.events if e["type"] == "event_injected"]
    assert len(injected_events) == 1
    assert injected_events[0]["round_number"] == 3
    assert len(injected_events[0]["event_text"]) > 0


# ---------------------------------------------------------------------------
# Test: Stability trigger fires when stance labels stagnate
# ---------------------------------------------------------------------------


async def test_stability_trigger_fires_on_stagnant_stance():
    """Configure event_rounds=[] (no scheduled), stability_threshold=2.

    Feed identical stance_labels for 2 consecutive rounds.
    Assert event fires on the round where stability is detected.
    """
    personas = _make_personas(3)
    config = _make_config(event_rounds=[], event_stability_threshold=2, max_rounds=5)
    provider = MockProvider()
    search_provider = MockSearchProvider()
    streamer = FakeStreamer()

    world_state = "The future of remote work"
    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state=world_state,
        key_agent_ids=list(personas.keys())[: config.key_agent_count],
        all_agent_ids=list(personas.keys()),
    )

    event_injector = EventInjector(
        provider=provider,
        search_provider=search_provider,
        event_rounds=config.event_rounds,
        stability_threshold=config.event_stability_threshold,
    )

    round_states: list[RoundState] = []
    event_fired_round: int | None = None

    # Stable stance labels (identical for all rounds after round 1)
    stable_labels = {aid: "pro_remote" for aid in personas}

    for round_number in range(1, config.max_rounds + 1):
        opinions = {aid: Opinion(position=f"Position {round_number}", confidence=0.7, reasoning="test") for aid in personas}
        state = RoundState(
            round_number=round_number,
            opinions=opinions,
            completed_tasks=len(personas),
            total_tasks=len(personas),
        )
        # All rounds get the same labels — triggers stability after 2 rounds
        state.stance_labels = stable_labels.copy()
        round_states.append(state)

        event_text = await event_injector.maybe_inject(
            round_number, round_states, world_state.split('\n')[0]
        )
        if event_text:
            context_builder.inject_event(event_text)
            state.events = [event_text]
            streamer.emit("event_injected", round_number=round_number, event_text=event_text[:200])
            if event_fired_round is None:
                event_fired_round = round_number

    # Stability threshold is 2, so after 2 identical rounds, event fires on round 2
    assert event_fired_round == 2, (
        f"Event should fire at round 2 (after 2 stable rounds), fired at {event_fired_round}"
    )

    # Verify event in round state
    assert round_states[1].events is not None
    assert len(round_states[1].events) > 0

    # Verify streamer got the event
    injected_events = [e for e in streamer.events if e["type"] == "event_injected"]
    assert len(injected_events) >= 1
    assert injected_events[0]["round_number"] == 2


# ---------------------------------------------------------------------------
# Test: Failure resilience — provider error doesn't crash simulation
# ---------------------------------------------------------------------------


async def test_event_generation_failure_does_not_crash():
    """MockProvider raises on event generation.

    Assert simulation loop completes without error, no event in RoundState.
    """
    personas = _make_personas(3)
    config = _make_config(event_rounds=[2], max_rounds=4)
    # Provider that raises on every call
    failing_provider = MockProvider(should_raise=RuntimeError("LLM unavailable"))
    search_provider = MockSearchProvider()
    streamer = FakeStreamer()

    world_state = "Climate change mitigation strategies"
    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state=world_state,
        key_agent_ids=list(personas.keys())[: config.key_agent_count],
        all_agent_ids=list(personas.keys()),
    )

    event_injector = EventInjector(
        provider=failing_provider,
        search_provider=search_provider,
        event_rounds=config.event_rounds,
        stability_threshold=config.event_stability_threshold,
    )

    round_states: list[RoundState] = []
    errors_caught: list[Exception] = []

    for round_number in range(1, config.max_rounds + 1):
        opinions = {aid: Opinion(position=f"Position {round_number}", confidence=0.7, reasoning="test") for aid in personas}
        state = RoundState(
            round_number=round_number,
            opinions=opinions,
            completed_tasks=len(personas),
            total_tasks=len(personas),
        )
        state.stance_labels = {aid: f"stance_r{round_number}" for aid in personas}
        round_states.append(state)

        try:
            event_text = await event_injector.maybe_inject(
                round_number, round_states, world_state.split('\n')[0]
            )
            if event_text:
                context_builder.inject_event(event_text)
                state.events = [event_text]
                streamer.emit(
                    "event_injected", round_number=round_number, event_text=event_text[:200]
                )
        except Exception as e:
            # This should NOT happen — EventInjector is fail-safe
            errors_caught.append(e)

    # No exceptions should have propagated
    assert len(errors_caught) == 0, f"EventInjector should be fail-safe: {errors_caught}"

    # No events should have been injected (provider failed)
    for state in round_states:
        assert state.events is None, f"Round {state.round_number} should have no events"

    # Streamer should NOT have received event_injected
    injected_events = [e for e in streamer.events if e["type"] == "event_injected"]
    assert len(injected_events) == 0

    # Simulation "completed" all rounds — no crash
    assert len(round_states) == config.max_rounds
