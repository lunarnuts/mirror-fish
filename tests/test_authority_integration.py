"""Integration tests for game-theoretic engine modules.

Verifies ActionProcessor → AuthorityManager + CoalitionTracker → OvertonTracker
compose correctly across multi-round scenarios.
"""

from __future__ import annotations

import pytest

from mirrorfish.engine.actions import ActionEffects, ActionProcessor
from mirrorfish.engine.authority import AuthorityManager
from mirrorfish.engine.coalition import CoalitionTracker
from mirrorfish.engine.overton import OvertonTracker
from mirrorfish.models_v2 import AgentAction, AgentOutput


def _make_output(
    action_type: str,
    public_statement: str = "I think X",
    target_agent_id: str | None = None,
    reframe_text: str | None = None,
) -> AgentOutput:
    """Helper to construct AgentOutput with minimal boilerplate."""
    return AgentOutput(
        belief="internal belief",
        public_statement=public_statement,
        confidence=0.8,
        reasoning="because reasons",
        action=AgentAction(
            type=action_type,
            target_agent_id=target_agent_id,
            reframe_text=reframe_text,
        ),
    )


class TestFullRoundSequence:
    """Tests that exercise the full pipeline within a single round."""

    def test_single_round_amplify_boosts_authority(self):
        """Agent B amplifies A → A's authority increases."""
        # Setup
        authority = AuthorityManager(amplify_boost=0.1)
        authority.initialize({"A": 0.7, "B": 0.5})

        outputs = {
            "A": _make_output("POST", public_statement="Position A"),
            "B": _make_output("AMPLIFY", target_agent_id="A"),
        }

        effects = ActionProcessor.process_round_actions(outputs)
        positions = {"A": "Position A", "B": ""}
        authority.update_after_round(effects, positions)

        state_a = authority.get_state("A")
        assert state_a is not None
        # dynamic_credibility started at 0.5, got +0.1 boost → 0.6
        assert state_a.credibility.dynamic_credibility == pytest.approx(0.6)
        # effective = 0.7*0.4 + 0.6*0.6 = 0.28 + 0.36 = 0.64
        assert state_a.credibility.effective_authority == pytest.approx(0.64)

    def test_single_round_counter_penalizes(self):
        """Agent B counters A → A's authority decreases."""
        authority = AuthorityManager(counter_penalty=0.1)
        authority.initialize({"A": 0.7, "B": 0.5})

        outputs = {
            "A": _make_output("POST", public_statement="Position A"),
            "B": _make_output("COUNTER", target_agent_id="A"),
        }

        effects = ActionProcessor.process_round_actions(outputs)
        authority.update_after_round(effects, {"A": "Position A", "B": ""})

        state_a = authority.get_state("A")
        assert state_a is not None
        # 0.5 - 0.1 = 0.4
        assert state_a.credibility.dynamic_credibility == pytest.approx(0.4)

    def test_single_round_coalition_signals_tracked(self):
        """Mutual COALITION signals in one round register as mutual support."""
        coalition = CoalitionTracker(formation_rounds=1)

        outputs = {
            "A": _make_output("COALITION", target_agent_id="B"),
            "B": _make_output("COALITION", target_agent_id="A"),
        }

        effects = ActionProcessor.process_round_actions(outputs)
        coalitions = coalition.update_after_round(effects, round_number=1)

        # formation_rounds=1 so immediate formation
        assert len(coalitions) == 1
        assert set(coalitions[0].member_ids) == {"A", "B"}

    def test_single_round_overton_shift_with_high_authority(self):
        """High-authority agent outside window shifts it."""
        authority = AuthorityManager()
        authority.initialize({"A": 0.9})
        # Give A a boost to exceed default 0.7 threshold
        # base=0.9, dynamic=0.5 → effective=0.9*0.4+0.5*0.6=0.36+0.30=0.66
        # Need higher dynamic. Manually push it via a round of amplification.
        effects_boost = ActionEffects(amplifications={"A": ["B", "C", "D", "E"]})
        authority.update_after_round(effects_boost, {"A": "boost position"})
        # dynamic = 0.5 + 4*0.05 = 0.7 → effective = 0.9*0.4+0.7*0.6 = 0.36+0.42 = 0.78

        overton = OvertonTracker(authority_threshold=0.7, inclusion_threshold=0.3)
        overton.initialize(["climate action is needed"])

        # Agent A takes a new position outside the window
        auth_states = authority.get_states()
        overton.update_after_round(
            {"A": "economic growth is priority"},
            auth_states,
        )

        window = overton.get_window()
        assert "economic growth is priority" in window.window_positions


class TestMultiRoundScenario:
    """Multi-round scenario: coalition forms, authority rises, Overton shifts."""

    def test_three_round_full_pipeline(self):
        """3 rounds: mutual support → coalition; amplification → authority rise → Overton shift."""
        authority = AuthorityManager(amplify_boost=0.1, counter_penalty=0.05)
        authority.initialize({"A": 0.8, "B": 0.6, "C": 0.4})

        coalition = CoalitionTracker(formation_rounds=2)
        overton = OvertonTracker(authority_threshold=0.7, inclusion_threshold=0.3)
        overton.initialize(["status quo is fine"])

        # --- Round 1 ---
        outputs_r1 = {
            "A": _make_output("COALITION", target_agent_id="B", public_statement="We need change"),
            "B": _make_output("COALITION", target_agent_id="A", public_statement="I agree with A"),
            "C": _make_output("POST", public_statement="status quo is fine"),
        }
        effects_r1 = ActionProcessor.process_round_actions(outputs_r1)
        positions_r1 = {aid: o.public_statement for aid, o in outputs_r1.items()}

        authority.update_after_round(effects_r1, positions_r1)
        coalitions_r1 = coalition.update_after_round(effects_r1, round_number=1)
        overton.update_after_round(positions_r1, authority.get_states())

        # After 1 round, coalition not yet formed (need 2)
        assert len(coalitions_r1) == 0

        # --- Round 2 ---
        outputs_r2 = {
            "A": _make_output("COALITION", target_agent_id="B", public_statement="We need change"),
            "B": _make_output("AMPLIFY", target_agent_id="A", public_statement="I support A"),
            "C": _make_output("SILENT", public_statement=""),
        }
        effects_r2 = ActionProcessor.process_round_actions(outputs_r2)
        positions_r2 = {aid: o.public_statement for aid, o in outputs_r2.items()}

        authority.update_after_round(effects_r2, positions_r2)
        coalitions_r2 = coalition.update_after_round(effects_r2, round_number=2)
        overton.update_after_round(positions_r2, authority.get_states())

        # Coalition between A and B should now be formed
        assert len(coalitions_r2) == 1
        assert set(coalitions_r2[0].member_ids) == {"A", "B"}

        # A got amplified in round 2
        state_a = authority.get_state("A")
        assert state_a is not None
        assert state_a.amplification_count == 1

        # --- Round 3 ---
        # A continues pushing new position; B amplifies again
        outputs_r3 = {
            "A": _make_output("POST", public_statement="radical transformation needed"),
            "B": _make_output("AMPLIFY", target_agent_id="A", public_statement="A is right"),
            "C": _make_output("SILENT", public_statement=""),
        }
        effects_r3 = ActionProcessor.process_round_actions(outputs_r3)
        positions_r3 = {aid: o.public_statement for aid, o in outputs_r3.items()}

        authority.update_after_round(effects_r3, positions_r3)
        coalition.update_after_round(effects_r3, round_number=3)
        overton.update_after_round(positions_r3, authority.get_states())

        # A's authority should have risen significantly
        final_state_a = authority.get_state("A")
        assert final_state_a is not None
        # 2 amplifications total = 2*0.1 = +0.2 to dynamic (plus consistency bonuses)
        assert final_state_a.credibility.dynamic_credibility > 0.5

        # C should have decayed from 2 consecutive silences
        final_state_c = authority.get_state("C")
        assert final_state_c is not None
        assert final_state_c.consecutive_silence == 2
        assert final_state_c.credibility.dynamic_credibility < 0.5

        # The Overton window should have expanded
        window = overton.get_window()
        assert len(window.window_positions) > 1

    def test_multi_round_coalition_dissolution(self):
        """Coalition forms then dissolves after support lapses."""
        authority = AuthorityManager()
        authority.initialize({"A": 0.5, "B": 0.5})

        coalition = CoalitionTracker(formation_rounds=1, dissolve_rounds=2)

        # Round 1: mutual support → immediate formation
        outputs_r1 = {
            "A": _make_output("COALITION", target_agent_id="B"),
            "B": _make_output("COALITION", target_agent_id="A"),
        }
        effects_r1 = ActionProcessor.process_round_actions(outputs_r1)
        coalitions = coalition.update_after_round(effects_r1, round_number=1)
        assert len(coalitions) == 1

        # Round 2: no mutual support
        outputs_r2 = {
            "A": _make_output("POST"),
            "B": _make_output("POST"),
        }
        effects_r2 = ActionProcessor.process_round_actions(outputs_r2)
        coalitions = coalition.update_after_round(effects_r2, round_number=2)
        # Still alive (dissolve_rounds=2 means 2 rounds without support needed)
        assert len(coalitions) == 1

        # Round 3: still no mutual support → dissolved
        effects_r3 = ActionProcessor.process_round_actions(outputs_r2)
        coalitions = coalition.update_after_round(effects_r3, round_number=3)
        assert len(coalitions) == 0


class TestEdgeCases:
    """Edge cases: all-silent, empty rounds, degenerate inputs."""

    def test_all_silent_round(self):
        """All agents silent → decay everywhere, no coalitions, no window shift."""
        authority = AuthorityManager(silence_decay=0.05)
        authority.initialize({"A": 0.5, "B": 0.5, "C": 0.5})

        coalition = CoalitionTracker(formation_rounds=2)
        overton = OvertonTracker()
        overton.initialize(["initial position"])

        outputs = {
            "A": _make_output("SILENT", public_statement=""),
            "B": _make_output("SILENT", public_statement=""),
            "C": _make_output("SILENT", public_statement=""),
        }

        effects = ActionProcessor.process_round_actions(outputs)
        positions = {"A": "", "B": "", "C": ""}

        authority.update_after_round(effects, positions)
        coalitions = coalition.update_after_round(effects, round_number=1)
        overton.update_after_round(positions, authority.get_states())

        # All agents should have decayed
        for agent_id in ["A", "B", "C"]:
            state = authority.get_state(agent_id)
            assert state is not None
            assert state.consecutive_silence == 1
            # 0.5 - 0.05*1 = 0.45
            assert state.credibility.dynamic_credibility == pytest.approx(0.45)

        # No coalitions formed
        assert len(coalitions) == 0

        # Overton window unchanged
        window = overton.get_window()
        assert window.window_positions == ["initial position"]

    def test_empty_round(self):
        """Empty outputs dict → nothing changes for any module."""
        authority = AuthorityManager()
        authority.initialize({"A": 0.5, "B": 0.5})

        coalition = CoalitionTracker()
        overton = OvertonTracker()
        overton.initialize(["start"])

        # Process empty outputs
        effects = ActionProcessor.process_round_actions({})
        authority.update_after_round(effects, {})
        coalitions = coalition.update_after_round(effects, round_number=1)
        overton.update_after_round({}, authority.get_states())

        # Authority unchanged (no amplify/counter/silence)
        state = authority.get_state("A")
        assert state is not None
        assert state.credibility.dynamic_credibility == pytest.approx(0.5)

        # No coalitions
        assert len(coalitions) == 0

        # Overton unchanged
        window = overton.get_window()
        assert window.window_positions == ["start"]

    def test_all_agents_counter_each_other(self):
        """Every agent counters another → everyone's credibility drops."""
        authority = AuthorityManager(counter_penalty=0.1)
        authority.initialize({"A": 0.5, "B": 0.5, "C": 0.5})

        outputs = {
            "A": _make_output("COUNTER", target_agent_id="B"),
            "B": _make_output("COUNTER", target_agent_id="C"),
            "C": _make_output("COUNTER", target_agent_id="A"),
        }

        effects = ActionProcessor.process_round_actions(outputs)
        authority.update_after_round(effects, {"A": "pos", "B": "pos", "C": "pos"})

        # Each agent received one counter → -0.1
        for agent_id in ["A", "B", "C"]:
            state = authority.get_state(agent_id)
            assert state is not None
            assert state.credibility.dynamic_credibility == pytest.approx(0.4)

    def test_reframe_does_not_affect_authority(self):
        """REFRAME action doesn't boost or penalize anyone's authority."""
        authority = AuthorityManager()
        authority.initialize({"A": 0.5, "B": 0.5})

        outputs = {
            "A": _make_output("REFRAME", reframe_text="Let me reframe this"),
            "B": _make_output("POST", public_statement="My position"),
        }

        effects = ActionProcessor.process_round_actions(outputs)
        authority.update_after_round(effects, {"A": "reframe", "B": "My position"})

        # Neither gained nor lost
        state_a = authority.get_state("A")
        state_b = authority.get_state("B")
        assert state_a is not None
        assert state_b is not None
        assert state_a.credibility.dynamic_credibility == pytest.approx(0.5)
        assert state_b.credibility.dynamic_credibility == pytest.approx(0.5)

    def test_consistency_bonus_across_rounds(self):
        """Same position across rounds earns consistency bonus."""
        authority = AuthorityManager(consistency_bonus=0.05)
        authority.initialize({"A": 0.5})

        # Round 1
        effects = ActionProcessor.process_round_actions(
            {"A": _make_output("POST", public_statement="my stance")}
        )
        authority.update_after_round(effects, {"A": "my stance"})

        # Round 2 same position
        effects = ActionProcessor.process_round_actions(
            {"A": _make_output("POST", public_statement="my stance")}
        )
        authority.update_after_round(effects, {"A": "my stance"})

        state = authority.get_state("A")
        assert state is not None
        # 0.5 + 0.05 (consistency bonus in round 2) = 0.55
        assert state.credibility.dynamic_credibility == pytest.approx(0.55)


class TestPackageImports:
    """Verify all modules export correctly from mirrorfish.engine."""

    def test_import_action_processor(self):
        from mirrorfish.engine import ActionProcessor as AP
        assert AP is not None

    def test_import_action_effects(self):
        from mirrorfish.engine import ActionEffects as AE
        assert AE is not None

    def test_import_authority_manager(self):
        from mirrorfish.engine import AuthorityManager as AM
        assert AM is not None

    def test_import_coalition_tracker(self):
        from mirrorfish.engine import CoalitionTracker as CT
        assert CT is not None

    def test_import_overton_tracker(self):
        from mirrorfish.engine import OvertonTracker as OT
        assert OT is not None
