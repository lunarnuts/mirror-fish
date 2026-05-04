"""Tests for AuthorityManager credibility dynamics.

Covers: initialization, amplify boost, counter penalty, silence decay,
silence reset, consistency bonus, clamping, effective formula,
unknown agent_id handling, empty effects, and multi-agent scenarios.
"""

import pytest

from mirrorfish.engine.actions import ActionEffects
from mirrorfish.engine.authority import AuthorityManager


# --- Initialization ---


class TestInitialization:
    """Tests for AuthorityManager.initialize()."""

    def test_single_agent_init(self):
        mgr = AuthorityManager()
        mgr.initialize({"agent_a": 0.8})

        state = mgr.get_state("agent_a")
        assert state is not None
        assert state.agent_id == "agent_a"
        assert state.credibility.base_authority == 0.8
        assert state.credibility.dynamic_credibility == 0.5
        assert state.consecutive_silence == 0
        assert state.amplification_count == 0
        assert state.counter_count == 0

    def test_effective_authority_formula_on_init(self):
        mgr = AuthorityManager()
        mgr.initialize({"agent_a": 0.8})

        state = mgr.get_state("agent_a")
        # effective = 0.8 * 0.4 + 0.5 * 0.6 = 0.32 + 0.30 = 0.62
        assert state.credibility.effective_authority == pytest.approx(0.62)

    def test_multiple_agents_init(self):
        mgr = AuthorityManager()
        mgr.initialize({"a": 0.9, "b": 0.3, "c": 1.0})

        states = mgr.get_states()
        assert len(states) == 3
        assert states["a"].credibility.base_authority == 0.9
        assert states["b"].credibility.base_authority == 0.3
        assert states["c"].credibility.base_authority == 1.0

    def test_init_zero_base_authority(self):
        mgr = AuthorityManager()
        mgr.initialize({"agent_a": 0.0})

        state = mgr.get_state("agent_a")
        # effective = 0.0 * 0.4 + 0.5 * 0.6 = 0.30
        assert state.credibility.effective_authority == pytest.approx(0.30)

    def test_init_empty_agents(self):
        mgr = AuthorityManager()
        mgr.initialize({})

        assert mgr.get_states() == {}


# --- Amplification Boost ---


class TestAmplifyBoost:
    """Tests for amplification credibility boost."""

    def test_single_amplification(self):
        mgr = AuthorityManager(amplify_boost=0.1)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(amplifications={"target": ["booster"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        # 0.5 + 0.1 = 0.6
        assert state.credibility.dynamic_credibility == pytest.approx(0.6)

    def test_multiple_amplifications(self):
        mgr = AuthorityManager(amplify_boost=0.05)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(amplifications={"target": ["a", "b", "c"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        # 0.5 + 3*0.05 = 0.65
        assert state.credibility.dynamic_credibility == pytest.approx(0.65)

    def test_amplification_count_tracked(self):
        mgr = AuthorityManager(amplify_boost=0.05)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(amplifications={"target": ["a", "b"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        assert state.amplification_count == 2


# --- Counter Penalty ---


class TestCounterPenalty:
    """Tests for counter credibility penalty."""

    def test_single_counter(self):
        mgr = AuthorityManager(counter_penalty=0.1)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(counters={"target": ["attacker"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        # 0.5 - 0.1 = 0.4
        assert state.credibility.dynamic_credibility == pytest.approx(0.4)

    def test_multiple_counters(self):
        mgr = AuthorityManager(counter_penalty=0.05)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(counters={"target": ["a", "b", "c"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        # 0.5 - 3*0.05 = 0.35
        assert state.credibility.dynamic_credibility == pytest.approx(0.35)

    def test_counter_count_tracked(self):
        mgr = AuthorityManager(counter_penalty=0.05)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(counters={"target": ["a", "b", "c"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        assert state.counter_count == 3


# --- Silence Decay ---


class TestSilenceDecay:
    """Tests for silence decay accumulation."""

    def test_first_silent_round(self):
        mgr = AuthorityManager(silence_decay=0.02)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects(silent_agents=["agent"])
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        # consecutive_silence becomes 1, decay = 0.02 * 1 = 0.02
        # dynamic = 0.5 - 0.02 = 0.48
        assert state.consecutive_silence == 1
        assert state.credibility.dynamic_credibility == pytest.approx(0.48)

    def test_silence_accumulates(self):
        mgr = AuthorityManager(silence_decay=0.02)
        mgr.initialize({"agent": 0.5})

        for _ in range(3):
            effects = ActionEffects(silent_agents=["agent"])
            mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        # Round 1: consecutive=1, decay=0.02*1=0.02, dynamic=0.50-0.02=0.48
        # Round 2: consecutive=2, decay=0.02*2=0.04, dynamic=0.48-0.04=0.44
        # Round 3: consecutive=3, decay=0.02*3=0.06, dynamic=0.44-0.06=0.38
        assert state.consecutive_silence == 3
        assert state.credibility.dynamic_credibility == pytest.approx(0.38)

    def test_silence_reset_on_non_silent_action(self):
        mgr = AuthorityManager(silence_decay=0.02)
        mgr.initialize({"agent": 0.5})

        # Two silent rounds
        for _ in range(2):
            effects = ActionEffects(silent_agents=["agent"])
            mgr.update_after_round(effects, {})

        # Then a non-silent round (agent not in silent_agents)
        effects = ActionEffects()
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        assert state.consecutive_silence == 0

    def test_silence_reset_restarts_accumulation(self):
        mgr = AuthorityManager(silence_decay=0.02)
        mgr.initialize({"agent": 0.5})

        # One silent round
        effects = ActionEffects(silent_agents=["agent"])
        mgr.update_after_round(effects, {})
        # dynamic = 0.5 - 0.02 = 0.48

        # One non-silent round (no change from silence)
        effects = ActionEffects()
        mgr.update_after_round(effects, {})
        # consecutive resets to 0

        # Another silent round — starts from consecutive=1 again
        effects = ActionEffects(silent_agents=["agent"])
        mgr.update_after_round(effects, {})
        # consecutive=1, decay=0.02*1=0.02, dynamic=0.48-0.02=0.46

        state = mgr.get_state("agent")
        assert state.consecutive_silence == 1
        assert state.credibility.dynamic_credibility == pytest.approx(0.46)


# --- Consistency Bonus ---


class TestConsistencyBonus:
    """Tests for position consistency bonus."""

    def test_no_bonus_on_first_round(self):
        mgr = AuthorityManager(consistency_bonus=0.03)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects()
        mgr.update_after_round(effects, {"agent": "position A"})

        state = mgr.get_state("agent")
        # No last_position, so no bonus
        assert state.credibility.dynamic_credibility == pytest.approx(0.5)

    def test_bonus_on_same_position(self):
        mgr = AuthorityManager(consistency_bonus=0.03)
        mgr.initialize({"agent": 0.5})

        # Round 1: establish position
        effects = ActionEffects()
        mgr.update_after_round(effects, {"agent": "position A"})

        # Round 2: same position → bonus
        mgr.update_after_round(effects, {"agent": "position A"})

        state = mgr.get_state("agent")
        # 0.5 + 0.03 = 0.53
        assert state.credibility.dynamic_credibility == pytest.approx(0.53)

    def test_no_bonus_on_position_change(self):
        mgr = AuthorityManager(consistency_bonus=0.03)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects()
        mgr.update_after_round(effects, {"agent": "position A"})
        mgr.update_after_round(effects, {"agent": "position B"})

        state = mgr.get_state("agent")
        # No bonus — position changed
        assert state.credibility.dynamic_credibility == pytest.approx(0.5)

    def test_no_bonus_on_empty_position(self):
        mgr = AuthorityManager(consistency_bonus=0.03)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects()
        mgr.update_after_round(effects, {"agent": "position A"})
        # Empty position this round — no bonus
        mgr.update_after_round(effects, {"agent": ""})

        state = mgr.get_state("agent")
        assert state.credibility.dynamic_credibility == pytest.approx(0.5)


# --- Clamping ---


class TestClamping:
    """Tests for dynamic_credibility clamping to [0.0, 1.0]."""

    def test_clamp_at_zero(self):
        mgr = AuthorityManager(counter_penalty=0.5)
        mgr.initialize({"agent": 0.5})

        # 0.5 - 2*0.5 = -0.5 → clamped to 0.0
        effects = ActionEffects(counters={"agent": ["a", "b"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        assert state.credibility.dynamic_credibility == 0.0

    def test_clamp_at_one(self):
        mgr = AuthorityManager(amplify_boost=0.5)
        mgr.initialize({"agent": 0.5})

        # 0.5 + 2*0.5 = 1.5 → clamped to 1.0
        effects = ActionEffects(amplifications={"agent": ["a", "b"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        assert state.credibility.dynamic_credibility == 1.0

    def test_effective_after_clamp_zero(self):
        mgr = AuthorityManager(counter_penalty=1.0)
        mgr.initialize({"agent": 0.8})

        effects = ActionEffects(counters={"agent": ["a"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        assert state.credibility.dynamic_credibility == 0.0
        # effective = 0.8 * 0.4 + 0.0 * 0.6 = 0.32
        assert state.credibility.effective_authority == pytest.approx(0.32)

    def test_effective_after_clamp_one(self):
        mgr = AuthorityManager(amplify_boost=1.0)
        mgr.initialize({"agent": 0.8})

        effects = ActionEffects(amplifications={"agent": ["a"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        assert state.credibility.dynamic_credibility == 1.0
        # effective = 0.8 * 0.4 + 1.0 * 0.6 = 0.32 + 0.60 = 0.92
        assert state.credibility.effective_authority == pytest.approx(0.92)


# --- Effective Authority Formula ---


class TestEffectiveAuthority:
    """Tests for effective_authority computation."""

    def test_formula_with_specific_values(self):
        mgr = AuthorityManager(amplify_boost=0.1)
        mgr.initialize({"agent": 0.7})

        effects = ActionEffects(amplifications={"agent": ["a"]})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        # dynamic = 0.5 + 0.1 = 0.6
        # effective = 0.7 * 0.4 + 0.6 * 0.6 = 0.28 + 0.36 = 0.64
        assert state.credibility.dynamic_credibility == pytest.approx(0.6)
        assert state.credibility.effective_authority == pytest.approx(0.64)

    def test_formula_updates_each_round(self):
        mgr = AuthorityManager(amplify_boost=0.1)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects(amplifications={"agent": ["a"]})
        mgr.update_after_round(effects, {})
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        # Round 1: dynamic = 0.5 + 0.1 = 0.6
        # Round 2: dynamic = 0.6 + 0.1 = 0.7
        # effective = 0.5 * 0.4 + 0.7 * 0.6 = 0.20 + 0.42 = 0.62
        assert state.credibility.dynamic_credibility == pytest.approx(0.7)
        assert state.credibility.effective_authority == pytest.approx(0.62)


# --- Unknown Agent Handling ---


class TestUnknownAgent:
    """Tests for graceful handling of unknown agent IDs."""

    def test_get_state_unknown_returns_none(self):
        mgr = AuthorityManager()
        mgr.initialize({"agent_a": 0.5})

        assert mgr.get_state("unknown_agent") is None

    def test_effects_for_unknown_agent_ignored(self):
        mgr = AuthorityManager(amplify_boost=0.1)
        mgr.initialize({"agent_a": 0.5})

        # Effects referencing an agent not in _states — should not crash
        effects = ActionEffects(
            amplifications={"unknown": ["agent_a"]},
            counters={"nonexistent": ["agent_a"]},
            silent_agents=["ghost"],
        )
        mgr.update_after_round(effects, {"unknown": "something"})

        # Original agent unchanged
        state = mgr.get_state("agent_a")
        assert state.credibility.dynamic_credibility == pytest.approx(0.5)


# --- Empty Effects ---


class TestEmptyEffects:
    """Tests for update with empty/neutral effects."""

    def test_empty_effects_no_change(self):
        mgr = AuthorityManager()
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects()
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        assert state.credibility.dynamic_credibility == pytest.approx(0.5)
        assert state.consecutive_silence == 0

    def test_empty_effects_preserves_all_agents(self):
        mgr = AuthorityManager()
        mgr.initialize({"a": 0.3, "b": 0.7})

        effects = ActionEffects()
        mgr.update_after_round(effects, {})

        states = mgr.get_states()
        assert len(states) == 2
        assert states["a"].credibility.dynamic_credibility == pytest.approx(0.5)
        assert states["b"].credibility.dynamic_credibility == pytest.approx(0.5)


# --- Combined Effects ---


class TestCombinedEffects:
    """Tests with multiple effect types in one round."""

    def test_amplify_and_counter_same_agent(self):
        mgr = AuthorityManager(amplify_boost=0.1, counter_penalty=0.05)
        mgr.initialize({"target": 0.5})

        effects = ActionEffects(
            amplifications={"target": ["a"]},
            counters={"target": ["b"]},
        )
        mgr.update_after_round(effects, {})

        state = mgr.get_state("target")
        # 0.5 + 0.1 - 0.05 = 0.55
        assert state.credibility.dynamic_credibility == pytest.approx(0.55)

    def test_silence_plus_counter(self):
        mgr = AuthorityManager(counter_penalty=0.1, silence_decay=0.02)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects(
            counters={"agent": ["attacker"]},
            silent_agents=["agent"],
        )
        mgr.update_after_round(effects, {})

        state = mgr.get_state("agent")
        # 0.5 - 0.1 (counter) - 0.02*1 (silence) = 0.38
        assert state.credibility.dynamic_credibility == pytest.approx(0.38)

    def test_consistency_plus_amplify(self):
        mgr = AuthorityManager(amplify_boost=0.05, consistency_bonus=0.03)
        mgr.initialize({"agent": 0.5})

        effects = ActionEffects()
        mgr.update_after_round(effects, {"agent": "pos"})

        effects = ActionEffects(amplifications={"agent": ["a"]})
        mgr.update_after_round(effects, {"agent": "pos"})

        state = mgr.get_state("agent")
        # Round 2: 0.5 + 0.05 (amplify) + 0.03 (consistency) = 0.58
        assert state.credibility.dynamic_credibility == pytest.approx(0.58)

    def test_multi_agent_independent_updates(self):
        mgr = AuthorityManager(amplify_boost=0.1, counter_penalty=0.1)
        mgr.initialize({"alice": 0.5, "bob": 0.5})

        effects = ActionEffects(
            amplifications={"alice": ["bob"]},
            counters={"bob": ["alice"]},
        )
        mgr.update_after_round(effects, {})

        alice = mgr.get_state("alice")
        bob = mgr.get_state("bob")
        assert alice.credibility.dynamic_credibility == pytest.approx(0.6)
        assert bob.credibility.dynamic_credibility == pytest.approx(0.4)
