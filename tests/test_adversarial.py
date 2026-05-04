"""Tests for adversarial camp assignment and ContextBuilder integration."""

from __future__ import annotations

import pytest

from mirrorfish.engine.adversarial import (
    assign_camps,
    get_camp_instruction,
    get_tension_instruction,
)
from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.models import AgentPersona, Opinion, WorkItem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def persona_registry() -> dict[str, AgentPersona]:
    """Registry with 3 key agents and 2 crowd agents."""
    return {
        "key_1": AgentPersona(
            id="key_1",
            name="Alice",
            role="economist",
            background="PhD in behavioral economics",
            traits=["analytical", "skeptical"],
            initial_opinion=Opinion(
                position="cautiously optimistic",
                confidence=0.7,
                reasoning="historical patterns suggest growth",
            ),
            influence_factors="strong empirical evidence",
        ),
        "key_2": AgentPersona(
            id="key_2",
            name="Bob",
            role="journalist",
            background="Technology reporter for 10 years",
            traits=["curious", "contrarian"],
        ),
        "key_3": AgentPersona(
            id="key_3",
            name="Carol",
            role="engineer",
            background="Senior software engineer at a startup",
            traits=["pragmatic", "detail-oriented"],
        ),
        "crowd_1": AgentPersona(
            id="crowd_1",
            name="Crowd Member 1",
            role="general public",
            background="Office worker",
            traits=["moderate"],
        ),
        "crowd_2": AgentPersona(
            id="crowd_2",
            name="Crowd Member 2",
            role="general public",
            background="Student",
            traits=["enthusiastic"],
        ),
    }


@pytest.fixture
def key_agent_ids() -> list[str]:
    return ["key_1", "key_2", "key_3"]


@pytest.fixture
def all_agent_ids() -> list[str]:
    return ["key_1", "key_2", "key_3", "crowd_1", "crowd_2"]


# ===========================================================================
# assign_camps Tests
# ===========================================================================


class TestAssignCamps:
    """Tests for assign_camps() deterministic camp assignment."""

    def test_two_key_agents_get_pro_anti(self, persona_registry):
        """First key agent → 'pro', second → 'anti'."""
        camps = assign_camps(persona_registry, ["key_1", "key_2"])
        assert camps["key_1"] == "pro"
        assert camps["key_2"] == "anti"

    def test_three_key_agents_third_is_neutral(self, persona_registry):
        """Third and subsequent key agents → 'neutral'."""
        camps = assign_camps(persona_registry, ["key_1", "key_2", "key_3"])
        assert camps["key_1"] == "pro"
        assert camps["key_2"] == "anti"
        assert camps["key_3"] == "neutral"

    def test_single_key_agent_is_pro(self, persona_registry):
        """Single key agent → 'pro'."""
        camps = assign_camps(persona_registry, ["key_1"])
        assert camps["key_1"] == "pro"
        assert len(camps) == 1

    def test_empty_key_agents(self, persona_registry):
        """No key agents → empty mapping."""
        camps = assign_camps(persona_registry, [])
        assert camps == {}

    def test_unknown_agent_skipped(self, persona_registry):
        """Agent not in persona_registry is skipped with warning."""
        camps = assign_camps(persona_registry, ["unknown_agent", "key_1", "key_2"])
        assert "unknown_agent" not in camps
        assert camps["key_1"] == "anti"  # shifted due to skip of unknown
        assert camps["key_2"] == "neutral"

    def test_only_key_agents_in_result(self, persona_registry):
        """Crowd agents do not appear in camp mapping."""
        camps = assign_camps(persona_registry, ["key_1", "key_2", "key_3"])
        assert "crowd_1" not in camps
        assert "crowd_2" not in camps


# ===========================================================================
# get_camp_instruction Tests
# ===========================================================================


class TestGetCampInstruction:
    """Tests for get_camp_instruction()."""

    def test_pro_instruction_is_nonempty(self):
        """Pro camp instruction is a non-empty string."""
        instruction = get_camp_instruction("pro")
        assert isinstance(instruction, str)
        assert len(instruction) > 0
        assert "SUPPORT" in instruction

    def test_anti_instruction_is_nonempty(self):
        """Anti camp instruction is a non-empty string."""
        instruction = get_camp_instruction("anti")
        assert isinstance(instruction, str)
        assert len(instruction) > 0
        assert "CHALLENGE" in instruction

    def test_neutral_instruction_is_nonempty(self):
        """Neutral camp instruction is a non-empty string."""
        instruction = get_camp_instruction("neutral")
        assert isinstance(instruction, str)
        assert len(instruction) > 0
        assert "SWING" in instruction

    def test_unknown_camp_returns_empty(self):
        """Unknown camp label returns empty string."""
        instruction = get_camp_instruction("unknown")
        assert instruction == ""

    def test_all_camps_differ(self):
        """Each camp instruction is distinct."""
        pro = get_camp_instruction("pro")
        anti = get_camp_instruction("anti")
        neutral = get_camp_instruction("neutral")
        assert pro != anti
        assert pro != neutral
        assert anti != neutral


# ===========================================================================
# get_tension_instruction Tests
# ===========================================================================


class TestGetTensionInstruction:
    """Tests for get_tension_instruction()."""

    def test_tension_instruction_is_nonempty(self):
        """Tension instruction is a non-empty string."""
        instruction = get_tension_instruction()
        assert isinstance(instruction, str)
        assert len(instruction) > 0

    def test_tension_instruction_mentions_counter_argument(self):
        """Tension instruction forces counter-argument articulation."""
        instruction = get_tension_instruction()
        assert "counter-argument" in instruction.lower()

    def test_tension_instruction_discourages_agreement(self):
        """Tension instruction discourages sycophantic agreement."""
        instruction = get_tension_instruction()
        # Should mention not agreeing merely
        assert "agree" in instruction.lower()


# ===========================================================================
# ContextBuilder Integration Tests
# ===========================================================================


class TestContextBuilderWithCamps:
    """Tests for ContextBuilder with camp assignments."""

    @pytest.mark.asyncio
    async def test_key_agent_with_camp_gets_camp_instruction(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Key agent assigned to a camp has camp text in system prompt."""
        camps = {"key_1": "pro", "key_2": "anti"}
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            camp_assignments=camps,
        )

        work_item = WorkItem(
            id="wi_camp_1",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)
        assert "DISPOSITION" in task.system_prompt
        assert "SUPPORT" in task.system_prompt

    @pytest.mark.asyncio
    async def test_anti_camp_agent_gets_challenge_instruction(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Anti camp agent has CHALLENGE text in system prompt."""
        camps = {"key_1": "pro", "key_2": "anti"}
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            camp_assignments=camps,
        )

        work_item = WorkItem(
            id="wi_camp_2",
            agent_id="key_2",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)
        assert "DISPOSITION" in task.system_prompt
        assert "CHALLENGE" in task.system_prompt

    @pytest.mark.asyncio
    async def test_unassigned_agent_has_no_camp_instruction(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Agent with no camp assignment has no DISPOSITION text."""
        camps = {"key_1": "pro", "key_2": "anti"}
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            camp_assignments=camps,
        )

        work_item = WorkItem(
            id="wi_camp_3",
            agent_id="key_3",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)
        assert "DISPOSITION" not in task.system_prompt


class TestContextBuilderWithTension:
    """Tests for ContextBuilder with tension instruction."""

    @pytest.mark.asyncio
    async def test_key_agent_gets_tension_instruction(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Key agent prompt contains tension instruction text."""
        tension = get_tension_instruction()
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            tension_instruction=tension,
        )

        work_item = WorkItem(
            id="wi_tension_key",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)
        assert "CRITICAL THINKING REQUIREMENT" in task.system_prompt
        assert "counter-argument" in task.system_prompt

    @pytest.mark.asyncio
    async def test_crowd_agents_get_tension_instruction(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Crowd batch prompt contains tension instruction text."""
        tension = get_tension_instruction()
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            tension_instruction=tension,
        )

        work_item = WorkItem(
            id="wi_tension_crowd",
            agent_id="crowd_batch",
            round_number=1,
            task_type="crowd",
            payload={"agent_ids": ["crowd_1", "crowd_2"]},
        )
        task = await builder.build_task(work_item)
        assert "CRITICAL THINKING REQUIREMENT" in task.system_prompt
        assert "counter-argument" in task.system_prompt

    @pytest.mark.asyncio
    async def test_no_tension_when_not_set(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Without tension_instruction, prompts have no CRITICAL THINKING text."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
        )

        work_item = WorkItem(
            id="wi_no_tension",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)
        assert "CRITICAL THINKING REQUIREMENT" not in task.system_prompt


class TestContextBuilderCombined:
    """Tests for ContextBuilder with both camps and tension."""

    @pytest.mark.asyncio
    async def test_camp_and_tension_both_present(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """Agent with camp assignment gets both camp and tension instructions."""
        camps = {"key_1": "pro"}
        tension = get_tension_instruction()
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
            camp_assignments=camps,
            tension_instruction=tension,
        )

        work_item = WorkItem(
            id="wi_combined",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
        )
        task = await builder.build_task(work_item)
        assert "DISPOSITION" in task.system_prompt
        assert "CRITICAL THINKING REQUIREMENT" in task.system_prompt
        # Camp comes before tension
        camp_pos = task.system_prompt.index("DISPOSITION")
        tension_pos = task.system_prompt.index("CRITICAL THINKING")
        assert camp_pos < tension_pos

    @pytest.mark.asyncio
    async def test_backward_compat_no_camps_no_tension(
        self, persona_registry, key_agent_ids, all_agent_ids
    ):
        """ContextBuilder without camps/tension still produces valid prompts."""
        builder = ContextBuilder(
            persona_registry=persona_registry,
            world_state="Debating AI regulation",
            key_agent_ids=key_agent_ids,
            all_agent_ids=all_agent_ids,
        )

        # Key task still works
        key_work = WorkItem(
            id="wi_compat_key2",
            agent_id="key_1",
            round_number=1,
            task_type="key",
            payload={},
        )
        key_task = await builder.build_task(key_work)
        assert "Alice" in key_task.system_prompt
        assert "OPINION:" in key_task.system_prompt
        assert "DISPOSITION" not in key_task.system_prompt
        assert "CRITICAL THINKING" not in key_task.system_prompt

        # Crowd task still works
        crowd_work = WorkItem(
            id="wi_compat_crowd2",
            agent_id="crowd_batch",
            round_number=1,
            task_type="crowd",
            payload={"agent_ids": ["crowd_1"]},
        )
        crowd_task = await builder.build_task(crowd_work)
        assert "crowd_1" in crowd_task.system_prompt
        assert "AGENT:" in crowd_task.system_prompt
