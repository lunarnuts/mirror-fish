"""Tests for mirrorfish.engine.actions — ActionProcessor and ActionEffects."""

import pytest

from mirrorfish.engine.actions import ActionEffects, ActionProcessor
from mirrorfish.models_v2 import AgentAction, AgentOutput


def _make_output(
    action_type: str,
    target_agent_id: str | None = None,
    reframe_text: str | None = None,
) -> AgentOutput:
    """Helper to build a minimal AgentOutput with a given action."""
    return AgentOutput(
        belief="test belief",
        public_statement="test statement",
        confidence=0.5,
        reasoning="test reasoning",
        action=AgentAction(
            type=action_type,
            target_agent_id=target_agent_id,
            reframe_text=reframe_text,
        ),
    )


# --- ActionEffects dataclass ---


class TestActionEffects:
    def test_default_construction(self):
        effects = ActionEffects()
        assert effects.amplifications == {}
        assert effects.counters == {}
        assert effects.coalition_signals == {}
        assert effects.reframes == {}
        assert effects.silent_agents == []

    def test_fields_are_independent_instances(self):
        """Each instance gets its own mutable containers."""
        e1 = ActionEffects()
        e2 = ActionEffects()
        e1.silent_agents.append("a1")
        assert e2.silent_agents == []


# --- Empty / degenerate inputs ---


class TestEmptyInputs:
    def test_empty_dict_returns_empty_effects(self):
        effects = ActionProcessor.process_round_actions({})
        assert effects.amplifications == {}
        assert effects.counters == {}
        assert effects.coalition_signals == {}
        assert effects.reframes == {}
        assert effects.silent_agents == []

    def test_none_like_empty(self):
        """Passing an empty dict is safe; no exceptions."""
        effects = ActionProcessor.process_round_actions({})
        assert isinstance(effects, ActionEffects)


# --- SILENT action ---


class TestSilentAction:
    def test_single_silent_agent(self):
        outputs = {"agent_a": _make_output("SILENT")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.silent_agents == ["agent_a"]

    def test_multiple_silent_agents(self):
        outputs = {
            "a1": _make_output("SILENT"),
            "a2": _make_output("SILENT"),
            "a3": _make_output("SILENT"),
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert set(effects.silent_agents) == {"a1", "a2", "a3"}

    def test_all_silent_round(self):
        """When everyone is silent, only silent_agents is populated."""
        outputs = {f"agent_{i}": _make_output("SILENT") for i in range(5)}
        effects = ActionProcessor.process_round_actions(outputs)
        assert len(effects.silent_agents) == 5
        assert effects.amplifications == {}
        assert effects.counters == {}
        assert effects.coalition_signals == {}
        assert effects.reframes == {}


# --- POST action ---


class TestPostAction:
    def test_post_does_not_appear_in_any_category(self):
        outputs = {"agent_a": _make_output("POST")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.amplifications == {}
        assert effects.counters == {}
        assert effects.coalition_signals == {}
        assert effects.reframes == {}
        assert effects.silent_agents == []


# --- AMPLIFY action ---


class TestAmplifyAction:
    def test_single_amplification(self):
        outputs = {"a1": _make_output("AMPLIFY", target_agent_id="a2")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.amplifications == {"a2": ["a1"]}

    def test_multiple_amplifiers_same_target(self):
        outputs = {
            "a1": _make_output("AMPLIFY", target_agent_id="a3"),
            "a2": _make_output("AMPLIFY", target_agent_id="a3"),
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert "a3" in effects.amplifications
        assert set(effects.amplifications["a3"]) == {"a1", "a2"}

    def test_amplify_self_targeting_ignored(self):
        outputs = {"a1": _make_output("AMPLIFY", target_agent_id="a1")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.amplifications == {}

    def test_amplify_missing_target_skipped(self):
        outputs = {"a1": _make_output("AMPLIFY", target_agent_id=None)}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.amplifications == {}


# --- COUNTER action ---


class TestCounterAction:
    def test_single_counter(self):
        outputs = {"a1": _make_output("COUNTER", target_agent_id="a2")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.counters == {"a2": ["a1"]}

    def test_multiple_counters_same_target(self):
        outputs = {
            "a1": _make_output("COUNTER", target_agent_id="a3"),
            "a2": _make_output("COUNTER", target_agent_id="a3"),
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert set(effects.counters["a3"]) == {"a1", "a2"}

    def test_counter_self_targeting_ignored(self):
        outputs = {"a1": _make_output("COUNTER", target_agent_id="a1")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.counters == {}

    def test_counter_missing_target_skipped(self):
        outputs = {"a1": _make_output("COUNTER", target_agent_id=None)}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.counters == {}


# --- COALITION action ---


class TestCoalitionAction:
    def test_single_coalition_signal(self):
        outputs = {"a1": _make_output("COALITION", target_agent_id="a2")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.coalition_signals == {"a2": ["a1"]}

    def test_multiple_coalition_signals_same_target(self):
        outputs = {
            "a1": _make_output("COALITION", target_agent_id="a3"),
            "a2": _make_output("COALITION", target_agent_id="a3"),
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert set(effects.coalition_signals["a3"]) == {"a1", "a2"}

    def test_coalition_self_targeting_ignored(self):
        outputs = {"a1": _make_output("COALITION", target_agent_id="a1")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.coalition_signals == {}

    def test_coalition_missing_target_skipped(self):
        outputs = {"a1": _make_output("COALITION", target_agent_id=None)}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.coalition_signals == {}


# --- REFRAME action ---


class TestReframeAction:
    def test_reframe_stores_text(self):
        outputs = {
            "a1": _make_output("REFRAME", reframe_text="The real issue is X")
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.reframes == {"a1": "The real issue is X"}

    def test_reframe_missing_text_stores_empty_string(self):
        outputs = {"a1": _make_output("REFRAME", reframe_text=None)}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.reframes == {"a1": ""}

    def test_multiple_reframes(self):
        outputs = {
            "a1": _make_output("REFRAME", reframe_text="reframe A"),
            "a2": _make_output("REFRAME", reframe_text="reframe B"),
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.reframes == {"a1": "reframe A", "a2": "reframe B"}


# --- Mixed actions in one round ---


class TestMixedRound:
    def test_all_action_types_in_one_round(self):
        outputs = {
            "a1": _make_output("AMPLIFY", target_agent_id="a2"),
            "a2": _make_output("COUNTER", target_agent_id="a3"),
            "a3": _make_output("COALITION", target_agent_id="a1"),
            "a4": _make_output("REFRAME", reframe_text="new frame"),
            "a5": _make_output("SILENT"),
            "a6": _make_output("POST"),
        }
        effects = ActionProcessor.process_round_actions(outputs)

        assert effects.amplifications == {"a2": ["a1"]}
        assert effects.counters == {"a3": ["a2"]}
        assert effects.coalition_signals == {"a1": ["a3"]}
        assert effects.reframes == {"a4": "new frame"}
        assert effects.silent_agents == ["a5"]

    def test_complex_round_multiple_targets(self):
        outputs = {
            "a1": _make_output("AMPLIFY", target_agent_id="a3"),
            "a2": _make_output("AMPLIFY", target_agent_id="a3"),
            "a3": _make_output("COUNTER", target_agent_id="a1"),
            "a4": _make_output("COUNTER", target_agent_id="a1"),
            "a5": _make_output("COALITION", target_agent_id="a3"),
            "a6": _make_output("COALITION", target_agent_id="a3"),
        }
        effects = ActionProcessor.process_round_actions(outputs)

        assert set(effects.amplifications["a3"]) == {"a1", "a2"}
        assert set(effects.counters["a1"]) == {"a3", "a4"}
        assert set(effects.coalition_signals["a3"]) == {"a5", "a6"}


# --- Self-targeting edge cases ---


class TestSelfTargeting:
    def test_self_amplify_ignored(self):
        outputs = {"a1": _make_output("AMPLIFY", target_agent_id="a1")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.amplifications == {}

    def test_self_counter_ignored(self):
        outputs = {"a1": _make_output("COUNTER", target_agent_id="a1")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.counters == {}

    def test_self_coalition_ignored(self):
        outputs = {"a1": _make_output("COALITION", target_agent_id="a1")}
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.coalition_signals == {}

    def test_mixed_with_some_self_targeting(self):
        """Valid actions alongside self-targeting: only valid ones appear."""
        outputs = {
            "a1": _make_output("AMPLIFY", target_agent_id="a1"),  # self → skip
            "a2": _make_output("AMPLIFY", target_agent_id="a1"),  # valid
        }
        effects = ActionProcessor.process_round_actions(outputs)
        assert effects.amplifications == {"a1": ["a2"]}
