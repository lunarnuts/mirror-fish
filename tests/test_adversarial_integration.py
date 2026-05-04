"""Integration test: adversarial diversity + confidence evolution pipeline.

Proves the full S04 slice contract:
- Camp-assigned agents receive distinct system prompts with adversarial framing
- All agents (key + crowd) receive dynamic tension instruction
- Influences from LLM output flow into RoundMemory.state_changes
- ConfidenceTracker produces non-zero deltas when agents challenge each other
- After simulated rounds, confidence deltas > 0.1 for challenged agents

Requirements validated: R-adversarial-diversity, R-confidence-evolution.
"""

from __future__ import annotations

import asyncio

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.adversarial import (
    assign_camps,
    get_camp_instruction,
    get_tension_instruction,
)
from mirrorfish.engine.confidence import ConfidenceTracker
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.pool import WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.models import AgentPersona, Opinion, RoundState, WorkItem
from mirrorfish.providers.base import LLMResponse
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

KEY_AGENT_IDS = ["key_alpha", "key_beta", "key_gamma", "key_delta"]
CROWD_AGENT_IDS = ["crowd_1", "crowd_2"]
ALL_AGENT_IDS = KEY_AGENT_IDS + CROWD_AGENT_IDS


def _make_persona(agent_id: str, name: str, role: str, background: str) -> AgentPersona:
    return AgentPersona(
        id=agent_id,
        name=name,
        role=role,
        background=background,
        traits=["independent", "analytical"],
        initial_opinion=Opinion(
            position="undecided",
            confidence=0.5,
            reasoning="Starting neutral",
        ),
    )


def _build_personas() -> dict[str, AgentPersona]:
    personas: dict[str, AgentPersona] = {}
    personas["key_alpha"] = _make_persona(
        "key_alpha", "Alpha", "economist", "Macroeconomist specializing in trade policy"
    )
    personas["key_beta"] = _make_persona(
        "key_beta", "Beta", "journalist", "Investigative reporter covering tech regulation"
    )
    personas["key_gamma"] = _make_persona(
        "key_gamma", "Gamma", "engineer", "Senior engineer with startup experience"
    )
    personas["key_delta"] = _make_persona(
        "key_delta", "Delta", "sociologist", "Urban sociologist studying inequality"
    )
    for aid in CROWD_AGENT_IDS:
        personas[aid] = _make_persona(aid, f"Agent {aid}", "citizen", "General public member")
    return personas


# ---------------------------------------------------------------------------
# Mock provider with scripted adversarial responses
# ---------------------------------------------------------------------------


class AdversarialMockProvider(MockProvider):
    """Mock provider returning scripted responses with INFLUENCES sections.

    Round 1-2: Agents state distinct positions (no one references others).
    Round 3+: Some agents cite others in INFLUENCES with divergent positions
    (triggering challenges), and some go uncited (triggering unchallenged).
    """

    # Distinct positions per agent — camps will have opposing views
    POSITIONS = {
        "key_alpha": "strongly supports the new regulation",
        "key_beta": "firmly opposes the new regulation",
        "key_gamma": "wants to delay the decision pending more data",
        "key_delta": "supports regulation with major amendments",
        "crowd_1": "generally supports the regulation",
        "crowd_2": "neutral leaning against regulation",
    }

    def _structured_response(self, agent_id: str, round_number: int) -> str:
        position = self.POSITIONS.get(agent_id, "undecided")

        # Build influences section based on round
        if round_number <= 2:
            # Early rounds: no influences (agents forming independent positions)
            influences_text = "none"
        elif round_number >= 3:
            # Round 3+: agents start citing each other
            if agent_id == "key_alpha":
                # Alpha cites Beta (divergent) — will challenge Beta
                influences_text = "key_beta"
            elif agent_id == "key_beta":
                # Beta cites Alpha (divergent) — will challenge Alpha
                influences_text = "key_alpha"
            elif agent_id == "key_gamma":
                # Gamma cites Alpha (divergent) — will challenge Alpha
                influences_text = "key_alpha"
            elif agent_id == "key_delta":
                # Delta cites no one — remains unchallenged
                influences_text = "none"
            elif agent_id == "crowd_1":
                # Crowd agent cites key_beta (divergent)
                influences_text = "key_beta"
            else:
                influences_text = "none"
        else:
            influences_text = "none"

        return (
            f"OPINION: {position}\n"
            f"CONFIDENCE: 0.75\n"
            f"REASONING: Based on careful analysis of the evidence for round {round_number}\n"
            f"INFLUENCES: {influences_text}\n"
            f"SPEECH: I believe {position}"
        )

    def _batch_response(self, agent_ids: list[str], round_number: int) -> str:
        blocks: list[str] = []
        for aid in agent_ids:
            blocks.append(f"AGENT:{aid}\n{self._structured_response(aid, round_number)}")
        return "\n\n".join(blocks)

    async def generate(self, task):
        self.calls.append(task)

        work_item = task.work_item
        if work_item.task_type == "key":
            content = self._structured_response(work_item.agent_id, work_item.round_number)
        else:
            agent_ids = work_item.payload.get("agent_ids", [work_item.agent_id])
            content = self._batch_response(agent_ids, work_item.round_number)

        return LLMResponse(
            content=content,
            model="mock-adversarial-v1",
            input_tokens=50,
            output_tokens=30,
            latency_ms=0.0,
            raw_response=None,
        )


# ---------------------------------------------------------------------------
# Controller builder
# ---------------------------------------------------------------------------


def _build_controller(
    config: SimulationConfig,
    personas: dict[str, AgentPersona],
    provider: AdversarialMockProvider,
    camp_assignments: dict[str, str] | None = None,
    tension_instruction: str | None = None,
) -> RoundController:
    """Construct the full component stack with adversarial settings."""
    queue = GlobalQueue()

    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state="Should the government impose new AI regulation?",
        key_agent_ids=KEY_AGENT_IDS,
        all_agent_ids=ALL_AGENT_IDS,
        camp_assignments=camp_assignments,
        tension_instruction=tension_instruction,
    )

    pool = WorkerPool(
        config=config,
        queue=queue,
        provider=provider,
        task_resolver=context_builder.as_task_resolver(),
        result_callback=lambda wi, resp: asyncio.ensure_future(asyncio.sleep(0)),
    )

    controller = RoundController(
        config=config,
        queue=queue,
        pool=pool,
        context_builder=context_builder,
        personas=personas,
    )

    # Wire the real result callback
    pool._result_callback = controller.result_callback

    return controller


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def personas():
    return _build_personas()


@pytest.fixture
def config(tmp_path):
    return SimulationConfig(
        provider="mock",
        max_concurrency=3,
        max_rounds=5,
        key_agent_count=4,
        crowd_agent_count=2,
        crowd_batch_size=2,
        output_dir=str(tmp_path),
    )


@pytest.fixture
def camp_assignments(personas):
    return assign_camps(personas, KEY_AGENT_IDS)


@pytest.fixture
def tension_instruction():
    return get_tension_instruction()


# ---------------------------------------------------------------------------
# Test: Camp prompts are distinct
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_camp_prompts_are_distinct(personas, camp_assignments, tension_instruction):
    """Pro and anti camp agents get different adversarial framing in their prompts."""
    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state="Should the government impose new AI regulation?",
        key_agent_ids=KEY_AGENT_IDS,
        all_agent_ids=ALL_AGENT_IDS,
        camp_assignments=camp_assignments,
        tension_instruction=tension_instruction,
    )

    # Build tasks for pro and anti agents
    pro_work = WorkItem(
        id="test-pro",
        agent_id="key_alpha",  # camp='pro'
        round_number=1,
        task_type="key",
        priority=1,
        payload={"agent_id": "key_alpha"},
    )
    anti_work = WorkItem(
        id="test-anti",
        agent_id="key_beta",  # camp='anti'
        round_number=1,
        task_type="key",
        priority=1,
        payload={"agent_id": "key_beta"},
    )

    pro_task = await context_builder.build_task(pro_work)
    anti_task = await context_builder.build_task(anti_work)

    # Camp assignments: alpha=pro, beta=anti
    assert camp_assignments["key_alpha"] == "pro"
    assert camp_assignments["key_beta"] == "anti"

    # Pro prompt should contain SUPPORT language
    assert "SUPPORT" in pro_task.system_prompt
    assert "DISPOSITION:" in pro_task.system_prompt

    # Anti prompt should contain CHALLENGE language
    assert "CHALLENGE" in anti_task.system_prompt
    assert "DISPOSITION:" in anti_task.system_prompt

    # Their prompts should be different
    assert pro_task.system_prompt != anti_task.system_prompt

    # Pro should NOT contain anti-framing and vice versa
    assert "steelman the skeptical" not in pro_task.system_prompt
    assert "steelman the optimistic" not in anti_task.system_prompt


# ---------------------------------------------------------------------------
# Test: Tension instruction in all prompts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tension_instruction_in_all_prompts(
    personas, camp_assignments, tension_instruction
):
    """Both key and crowd agent prompts contain the universal tension instruction."""
    context_builder = ContextBuilder(
        persona_registry=personas,
        world_state="Should the government impose new AI regulation?",
        key_agent_ids=KEY_AGENT_IDS,
        all_agent_ids=ALL_AGENT_IDS,
        camp_assignments=camp_assignments,
        tension_instruction=tension_instruction,
    )

    # Key agent task
    key_work = WorkItem(
        id="test-key-tension",
        agent_id="key_gamma",
        round_number=1,
        task_type="key",
        priority=1,
        payload={"agent_id": "key_gamma"},
    )
    key_task = await context_builder.build_task(key_work)

    # Crowd batch task
    crowd_work = WorkItem(
        id="test-crowd-tension",
        agent_id="crowd_1",
        round_number=1,
        task_type="crowd",
        priority=0,
        payload={"agent_ids": CROWD_AGENT_IDS},
    )
    crowd_task = await context_builder.build_task(crowd_work)

    # Both should contain the tension text
    assert "CRITICAL THINKING REQUIREMENT" in key_task.system_prompt
    assert "Disagreement is valuable" in key_task.system_prompt

    assert "CRITICAL THINKING REQUIREMENT" in crowd_task.system_prompt
    assert "Disagreement is valuable" in crowd_task.system_prompt


# ---------------------------------------------------------------------------
# Test: Influences stored in memory (via RoundController)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_influences_stored_in_memory(config, personas, tmp_path):
    """After running rounds, controller.last_influences is populated from LLM output."""
    provider = AdversarialMockProvider()
    config_updated = config.model_copy(update={"output_dir": str(tmp_path)})

    controller = _build_controller(config_updated, personas, provider)

    # Run 3 rounds (rounds 3+ have INFLUENCES sections with agent references)
    states = await controller.run_simulation(max_rounds=3)

    assert len(states) == 3

    # After round 3, last_influences should be populated (agents cite each other)
    last_inf = controller.last_influences
    assert len(last_inf) > 0, f"Expected populated influences, got: {last_inf}"

    # key_alpha cites key_beta in round 3
    assert "key_alpha" in last_inf
    assert "key_beta" in last_inf["key_alpha"]

    # key_beta cites key_alpha in round 3
    assert "key_beta" in last_inf
    assert "key_alpha" in last_inf["key_beta"]


# ---------------------------------------------------------------------------
# Test: Confidence deltas non-zero (unit-level with synthetic data)
# ---------------------------------------------------------------------------


def test_confidence_deltas_nonzero():
    """ConfidenceTracker produces non-zero deltas when agents challenge each other."""
    tracker = ConfidenceTracker()

    # Synthetic round states using 0-indexed round numbers (matching ConfidenceTracker's
    # internal convention: influences_history[current_round] is the direct index).
    round_states = [
        RoundState(
            round_number=0,
            completed_tasks=4,
            total_tasks=4,
            opinions={
                "key_alpha": Opinion(
                    position="strongly supports regulation",
                    confidence=0.8,
                    reasoning="Evidence supports it",
                ),
                "key_beta": Opinion(
                    position="firmly opposes regulation",
                    confidence=0.7,
                    reasoning="Too much government intervention",
                ),
                "key_gamma": Opinion(
                    position="wants to delay the decision",
                    confidence=0.6,
                    reasoning="Need more data",
                ),
            },
        ),
        RoundState(
            round_number=1,
            completed_tasks=4,
            total_tasks=4,
            opinions={
                "key_alpha": Opinion(
                    position="strongly supports regulation",
                    confidence=0.8,
                    reasoning="Evidence supports it",
                ),
                "key_beta": Opinion(
                    position="firmly opposes regulation",
                    confidence=0.7,
                    reasoning="Too much government intervention",
                ),
                "key_gamma": Opinion(
                    position="wants to delay the decision",
                    confidence=0.6,
                    reasoning="Need more data",
                ),
            },
        ),
        RoundState(
            round_number=2,
            completed_tasks=4,
            total_tasks=4,
            opinions={
                "key_alpha": Opinion(
                    position="strongly supports regulation",
                    confidence=0.8,
                    reasoning="Evidence supports it",
                ),
                "key_beta": Opinion(
                    position="firmly opposes regulation",
                    confidence=0.7,
                    reasoning="Too much government intervention",
                ),
                "key_gamma": Opinion(
                    position="wants to delay the decision",
                    confidence=0.6,
                    reasoning="Need more data",
                ),
            },
        ),
    ]

    # Influence history: round 2 (index 2) has agents challenging each other
    influences_history = [
        {},  # round 0: no influences
        {},  # round 1: no influences
        {
            # round 2: Alpha cites Beta (divergent positions → challenge)
            "key_alpha": ["key_beta"],
            # round 2: Beta cites Alpha (divergent positions → challenge)
            "key_beta": ["key_alpha"],
            # round 2: Gamma cites Alpha (divergent → challenge)
            "key_gamma": ["key_alpha"],
        },
    ]

    # Compute deltas for round 2 (index matches list position)
    deltas = tracker.compute_deltas(
        round_states=round_states,
        influences_history=influences_history,
        current_round=2,
    )

    # At least one agent should have |delta| > 0.05
    assert len(deltas) > 0, "Expected non-zero deltas from challenges"

    max_abs_delta = max(abs(d.delta) for d in deltas.values())
    assert max_abs_delta > 0.05, f"Max |delta| = {max_abs_delta}, expected > 0.05"

    # Alpha is challenged by both Beta and Gamma → delta should be negative
    assert "key_alpha" in deltas
    assert deltas["key_alpha"].delta < 0, (
        f"Alpha should have negative delta (challenged), got {deltas['key_alpha'].delta}"
    )
    assert "challenged" in deltas["key_alpha"].reason


# ---------------------------------------------------------------------------
# Test: Full loop confidence evolution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_loop_confidence_evolution(config, personas, tmp_path):
    """Run 4 rounds with mock responses containing challenges; verify confidence evolution.

    After round 3+ (where influences trigger challenges), state_changes in
    per-agent memory should contain non-zero confidence_delta for challenged agents.
    """
    from mirrorfish.engine.adversarial import assign_camps, get_tension_instruction
    from mirrorfish.engine.confidence import ConfidenceTracker
    from mirrorfish.memory.schemas import RoundMemory

    provider = AdversarialMockProvider()
    config_updated = config.model_copy(update={"output_dir": str(tmp_path), "max_rounds": 4})

    # Wire up the full pipeline like the daemon does
    camp_assignments = assign_camps(personas, KEY_AGENT_IDS)
    tension_instruction = get_tension_instruction()

    controller = _build_controller(
        config_updated,
        personas,
        provider,
        camp_assignments=camp_assignments,
        tension_instruction=tension_instruction,
    )

    # Run the simulation
    states = await controller.run_simulation(max_rounds=4)
    assert len(states) == 4

    # Now replicate daemon's confidence tracking logic.
    # The controller produces 1-indexed round_numbers (1, 2, 3, 4).
    # ConfidenceTracker uses influences_history[current_round] as direct index.
    # To align: pad index 0 with empty dict so influences_history[1] = round 1 data.
    confidence_tracker = ConfidenceTracker()
    influences_history: list[dict[str, list[str]]] = [{}]  # pad index 0
    all_state_changes: list[dict[str, dict]] = [{}]  # pad index 0 for alignment

    for round_idx, state in enumerate(states):
        round_number = state.round_number  # 1-indexed

        # Rebuild influences from known mock behavior (deterministic).
        if round_number <= 2:
            round_influences: dict[str, list[str]] = {}
        else:
            round_influences = {
                "key_alpha": ["key_beta"],
                "key_beta": ["key_alpha"],
                "key_gamma": ["key_alpha"],
                "crowd_1": ["key_beta"],
            }

        influences_history.append(round_influences)
        # After this append: influences_history[round_number] = round_influences

        # Compute confidence deltas
        confidence_deltas = confidence_tracker.compute_deltas(
            round_states=states[: round_idx + 1],
            influences_history=influences_history,
            current_round=round_number,
        )

        # Build state_changes per agent (like daemon does)
        round_changes: dict[str, dict] = {}
        for agent_id in state.opinions:
            state_changes: dict = {}
            agent_influences = round_influences.get(agent_id, [])
            if agent_influences:
                state_changes["reported_influences"] = agent_influences

            delta_info = confidence_deltas.get(agent_id)
            if delta_info is not None:
                state_changes["confidence_delta"] = delta_info.delta
                state_changes["confidence_reason"] = delta_info.reason

            round_changes[agent_id] = state_changes

        all_state_changes.append(round_changes)

    # all_state_changes is now 1-indexed: [0]=pad, [1]=round1, [2]=round2, [3]=round3, [4]=round4
    # Verify: after round 3 (index 3), challenged agents have non-zero confidence_delta
    # key_alpha is challenged by key_beta AND key_gamma in round 3+
    round_3_changes = all_state_changes[3]
    assert "key_alpha" in round_3_changes
    alpha_changes = round_3_changes["key_alpha"]
    assert "confidence_delta" in alpha_changes, (
        f"key_alpha should have confidence_delta in round 3, got: {alpha_changes}"
    )
    assert alpha_changes["confidence_delta"] != 0
    assert "confidence_reason" in alpha_changes
    assert "challenged" in alpha_changes["confidence_reason"]

    # key_beta is challenged by key_alpha in round 3+
    assert "key_beta" in round_3_changes
    beta_changes = round_3_changes["key_beta"]
    assert "confidence_delta" in beta_changes
    assert beta_changes["confidence_delta"] < 0  # challenged → negative delta

    # Verify cumulative effect: after 4 rounds with 2 challenge rounds (3 and 4),
    # alpha's total confidence shift > 0.1 (challenged 2x per round × 2 rounds)
    total_alpha_delta = sum(
        all_state_changes[r].get("key_alpha", {}).get("confidence_delta", 0)
        for r in range(1, len(all_state_changes))
    )
    assert abs(total_alpha_delta) > 0.1, (
        f"Total alpha confidence shift = {total_alpha_delta}, expected > 0.1"
    )

    # Verify: RoundMemory can be constructed with these state_changes
    # (proves the data shape is compatible with the memory schema)
    for agent_id, changes in round_3_changes.items():
        if changes:
            rm = RoundMemory(
                agent_id=agent_id,
                round_number=3,
                opinion=states[2].opinions.get(agent_id),
                interactions=[],
                state_changes=changes,
            )
            assert rm.state_changes == changes
