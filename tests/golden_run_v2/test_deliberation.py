"""Golden run v2 — end-to-end deliberation integration test.

Exercises ALL M002 components in the same wiring order as daemon.py:
run_round → memory write → influences accumulation → confidence computation
→ stance extraction → event injection → stop check.

Asserts 5 structural properties:
1. Position diversity (3+ distinct stance clusters in final round)
2. Opinion drift (2+ agents change stance label round 1 vs final)
3. Cross-agent reference (at least 1 influences entry with valid agent ID)
4. Event injection (at least 1 round_state.events is non-empty)
5. Confidence evolution (>0.1 delta for 3+ agents)
"""

from __future__ import annotations

import pytest

from mirrorfish.engine.adversarial import assign_camps, get_tension_instruction
from mirrorfish.engine.confidence import ConfidenceTracker
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.convergence import ConvergenceDetector
from mirrorfish.engine.event_injector import EventInjector
from mirrorfish.engine.factory import build_simulation_stack
from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.stance import StanceExtractor
from mirrorfish.engine.stop_signal import StopSignal
from mirrorfish.memory.provider import create_memory_provider, create_quote_provider
from mirrorfish.memory.schemas import RoundMemory
from mirrorfish.memory.sliding_window import SlidingWindow
from mirrorfish.memory.store import MemoryStore
from mirrorfish.pipeline.search import MockSearchProvider

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _run_deliberation(provider, config, personas):
    """Run the full deliberation loop mirroring daemon.py wiring.

    Returns:
        Tuple of (round_states, influences_history, confidence_tracker, rounds_completed)
    """
    # Memory subsystem
    memory_store = MemoryStore(config.output_dir)
    memory_window = SlidingWindow(
        window_size=config.memory_window_size,
        token_budget=config.token_budget // 4,
    )
    memory_provider = create_memory_provider(memory_store, memory_window)
    quote_provider = create_quote_provider(memory_store, personas)

    # World state
    world_state = "Multi-agent deliberation on AI coding tools adoption"

    # Adversarial camps
    key_agent_ids = list(personas.keys())[: config.key_agent_count]
    all_agent_ids = list(personas.keys())
    camp_assignments = assign_camps(personas, key_agent_ids)
    tension_instruction = get_tension_instruction()

    # Context builder
    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state=world_state,
        key_agent_ids=key_agent_ids,
        all_agent_ids=all_agent_ids,
        memory_provider=memory_provider,
        quote_provider=quote_provider,
        camp_assignments=camp_assignments,
        tension_instruction=tension_instruction,
    )

    # Stance extraction
    stance_extractor = StanceExtractor(provider)

    # Event injection
    search_provider = MockSearchProvider()
    event_injector = EventInjector(
        provider=provider,
        search_provider=search_provider,
        event_rounds=config.event_rounds,
        stability_threshold=config.event_stability_threshold,
    )

    # Convergence detection + stop signal
    convergence_detector = ConvergenceDetector(
        threshold=config.convergence_threshold,
        stability_rounds=config.convergence_rounds,
    )
    stop_signal = StopSignal(
        convergence_detector=convergence_detector,
        max_rounds=config.max_rounds,
    )

    # Build simulation stack
    queue = GlobalQueue()
    controller, pool = build_simulation_stack(
        config=config,
        queue=queue,
        provider=provider,
        context_builder=context_builder,
        personas=personas,
        stop_signal=stop_signal,
    )

    # Initialize tracking
    confidence_tracker = ConfidenceTracker()
    influences_history: list[dict[str, list[str]]] = []

    # Start pool
    await pool.start()

    try:
        for round_number in range(1, config.max_rounds + 1):
            # 1. Execute round
            state = await controller.run_round(round_number)

            # 2. Write memory for each agent (mirrors daemon.py)
            for agent_id, opinion in state.opinions.items():
                agent_type = "key" if agent_id in key_agent_ids else "crowd"
                targets = determine_interaction_targets(
                    agent_id=agent_id,
                    all_agent_ids=all_agent_ids,
                    round_number=round_number,
                    agent_type=agent_type,
                    key_agent_ids=key_agent_ids,
                )
                interactions = [f"interacted_with:{tid}" for tid in targets]

                round_memory = RoundMemory(
                    agent_id=agent_id,
                    round_number=round_number,
                    opinion=opinion,
                    interactions=interactions,
                    state_changes={},
                    raw_context="",
                )
                memory_store.write_round(round_memory)

            # 3. Accumulate influences
            round_influences = controller.last_influences
            influences_history.append(round_influences)

            # 4. Compute confidence deltas
            confidence_tracker.compute_deltas(
                round_states=controller.round_states,
                influences_history=influences_history,
                current_round=round_number,
            )

            # 5. Extract stances
            labels = await stance_extractor.extract(state.opinions, round_number)
            state.stance_labels = labels

            # 6. Event injection
            event_text = await event_injector.maybe_inject(
                round_number, controller.round_states, world_state.split("\n")[0]
            )
            if event_text:
                context_builder.inject_event(event_text)
                state.events = [event_text]

            # 7. Stop check
            if stop_signal.should_stop(state):
                break
    finally:
        await pool.stop()

    return (
        controller.round_states,
        influences_history,
        confidence_tracker,
        len(controller.round_states),
    )


# ---------------------------------------------------------------------------
# Main integration test
# ---------------------------------------------------------------------------


async def test_golden_run_v2_deliberation(
    deliberation_provider, deliberation_config, deliberation_personas
):
    """End-to-end deliberation test asserting all 5 M002 success criteria."""
    round_states, influences_history, confidence_tracker, rounds_completed = (
        await _run_deliberation(
            deliberation_provider, deliberation_config, deliberation_personas
        )
    )

    # Sanity: we completed at least some rounds
    assert rounds_completed >= 1, "No rounds completed"

    # --- Assertion 1: Position diversity (3+ clusters) ---
    final_state = round_states[-1]
    assert final_state.stance_labels is not None, "Final round has no stance labels"
    unique_labels = set(final_state.stance_labels.values())
    assert len(unique_labels) >= 3, (
        f"Position diversity failed: only {len(unique_labels)} distinct labels, need 3+. "
        f"Labels: {unique_labels}"
    )

    # --- Assertion 2: Opinion drift (2+ agents changed stance) ---
    first_state = round_states[0]
    assert first_state.stance_labels is not None, "First round has no stance labels"
    drifted_agents = []
    for agent_id in first_state.stance_labels:
        if agent_id in final_state.stance_labels:
            if first_state.stance_labels[agent_id] != final_state.stance_labels[agent_id]:
                drifted_agents.append(agent_id)
    assert len(drifted_agents) >= 2, (
        f"Opinion drift failed: only {len(drifted_agents)} agents changed stance, need 2+. "
        f"Drifted: {drifted_agents}"
    )

    # --- Assertion 3: Cross-agent reference ---
    all_agent_ids = set(deliberation_personas.keys())
    found_cross_reference = False
    for round_influences in influences_history:
        for agent_id, influenced_by in round_influences.items():
            for ref_id in influenced_by:
                if ref_id in all_agent_ids and ref_id != agent_id:
                    found_cross_reference = True
                    break
            if found_cross_reference:
                break
        if found_cross_reference:
            break
    assert found_cross_reference, (
        "Cross-agent reference failed: no agent cited another valid agent ID in influences"
    )

    # --- Assertion 4: Event injection ---
    event_rounds = [rs for rs in round_states if rs.events]
    assert len(event_rounds) >= 1, (
        "Event injection failed: no round_state has non-empty .events"
    )

    # --- Assertion 5: Confidence evolution (>0.1 delta for 3+ agents) ---
    # Replay confidence across all rounds to collect cumulative deltas
    cumulative_deltas: dict[str, float] = {}
    replay_tracker = ConfidenceTracker()
    for i, rs in enumerate(round_states):
        round_num = rs.round_number
        deltas = replay_tracker.compute_deltas(
            round_states=round_states[: i + 1],
            influences_history=influences_history[: i + 1] if i < len(influences_history) else influences_history,
            current_round=round_num,
        )
        for agent_id, delta_info in deltas.items():
            cumulative_deltas[agent_id] = (
                cumulative_deltas.get(agent_id, 0.0) + abs(delta_info.delta)
            )

    agents_with_significant_delta = [
        aid for aid, total in cumulative_deltas.items() if total > 0.1
    ]
    assert len(agents_with_significant_delta) >= 3, (
        f"Confidence evolution failed: only {len(agents_with_significant_delta)} agents had "
        f">0.1 cumulative delta, need 3+. Deltas: {cumulative_deltas}"
    )


# ---------------------------------------------------------------------------
# Determinism test
# ---------------------------------------------------------------------------


async def test_golden_run_v2_deterministic(
    deliberation_provider, deliberation_config, deliberation_personas
):
    """Run deliberation twice — same provider should produce same stop point."""
    # First run
    _, _, _, rounds_1 = await _run_deliberation(
        deliberation_provider, deliberation_config, deliberation_personas
    )

    # Second run — fresh provider instance of same class
    from tests.golden_run_v2.conftest import DeliberationMockProvider

    provider2 = DeliberationMockProvider()
    _, _, _, rounds_2 = await _run_deliberation(
        provider2, deliberation_config, deliberation_personas
    )

    assert rounds_1 == rounds_2, (
        f"Determinism failed: first run completed {rounds_1} rounds, "
        f"second run completed {rounds_2} rounds"
    )
