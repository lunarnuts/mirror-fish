"""Tests for mirrorfish.engine.interaction — interaction targeting logic."""

import pytest

from mirrorfish.engine.interaction import determine_interaction_targets


# --- Fixtures ---

KEY_AGENTS = [f"key_{i}" for i in range(10)]
CROWD_AGENTS = [f"crowd_{i}" for i in range(20)]
ALL_AGENTS = KEY_AGENTS + CROWD_AGENTS


class TestKeyAgentTargeting:
    """Key agents should get 2-3 interaction partners from other key agents."""

    def test_returns_2_or_3_targets(self):
        """Key agents always get 2-3 targets."""
        for agent_id in KEY_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )
            assert 2 <= len(targets) <= 3, (
                f"Expected 2-3 targets for {agent_id}, got {len(targets)}"
            )

    def test_no_self_targeting(self):
        """Key agents never target themselves."""
        for round_number in range(1, 20):
            for agent_id in KEY_AGENTS:
                targets = determine_interaction_targets(
                    agent_id=agent_id,
                    all_agent_ids=ALL_AGENTS,
                    round_number=round_number,
                    agent_type="key",
                    key_agent_ids=KEY_AGENTS,
                )
                assert agent_id not in targets

    def test_targets_are_from_key_agents(self):
        """Key agents only target other key agents."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=ALL_AGENTS,
            round_number=1,
            agent_type="key",
            key_agent_ids=KEY_AGENTS,
        )
        for t in targets:
            assert t in KEY_AGENTS


class TestCrowdAgentTargeting:
    """Crowd agents should observe 1-2 key agents."""

    def test_returns_1_or_2_targets(self):
        """Crowd agents always get 1-2 key agent targets."""
        for agent_id in CROWD_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="crowd",
                key_agent_ids=KEY_AGENTS,
            )
            assert 1 <= len(targets) <= 2, (
                f"Expected 1-2 targets for {agent_id}, got {len(targets)}"
            )

    def test_no_self_targeting(self):
        """Crowd agents never target themselves."""
        for agent_id in CROWD_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="crowd",
                key_agent_ids=KEY_AGENTS,
            )
            assert agent_id not in targets

    def test_targets_are_key_agents(self):
        """Crowd agents only observe key agents."""
        for agent_id in CROWD_AGENTS[:5]:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=3,
                agent_type="crowd",
                key_agent_ids=KEY_AGENTS,
            )
            for t in targets:
                assert t in KEY_AGENTS


class TestDeterminism:
    """Same inputs must produce same outputs (seeded RNG)."""

    def test_same_round_same_agent_is_deterministic(self):
        """Calling twice with identical args returns identical results."""
        result_a = determine_interaction_targets(
            agent_id="key_3",
            all_agent_ids=ALL_AGENTS,
            round_number=5,
            agent_type="key",
            key_agent_ids=KEY_AGENTS,
        )
        result_b = determine_interaction_targets(
            agent_id="key_3",
            all_agent_ids=ALL_AGENTS,
            round_number=5,
            agent_type="key",
            key_agent_ids=KEY_AGENTS,
        )
        assert result_a == result_b

    def test_different_rounds_produce_different_targets(self):
        """Targets should vary across rounds (not identical every time)."""
        results = set()
        for round_number in range(1, 20):
            targets = determine_interaction_targets(
                agent_id="key_0",
                all_agent_ids=ALL_AGENTS,
                round_number=round_number,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )
            results.add(tuple(sorted(targets)))

        # With 10 key agents and random selection of 2-3, across 19 rounds
        # we should see multiple different target sets
        assert len(results) > 1, "Targets should vary across rounds"

    def test_different_agents_same_round_differ(self):
        """Different agents in the same round should get different targets."""
        results = set()
        for agent_id in KEY_AGENTS:
            targets = determine_interaction_targets(
                agent_id=agent_id,
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )
            results.add(tuple(sorted(targets)))

        # With 10 agents, very unlikely all get same targets
        assert len(results) > 1


class TestEdgeCases:
    """Edge cases: few agents, missing agents, etc."""

    def test_fewer_key_agents_than_requested(self):
        """If only 1 other key agent, returns just that one."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=["key_0", "key_1"],
            round_number=1,
            agent_type="key",
            key_agent_ids=["key_0", "key_1"],
        )
        assert targets == ["key_1"]

    def test_single_agent_returns_empty(self):
        """If agent is the only one, returns empty list."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=["key_0"],
            round_number=1,
            agent_type="key",
            key_agent_ids=["key_0"],
        )
        assert targets == []

    def test_crowd_with_no_key_agents_returns_empty(self):
        """Crowd agent with empty key_agent_ids returns empty."""
        targets = determine_interaction_targets(
            agent_id="crowd_0",
            all_agent_ids=["crowd_0"],
            round_number=1,
            agent_type="crowd",
            key_agent_ids=[],
        )
        assert targets == []

    def test_invalid_agent_id_raises(self):
        """Agent ID not in all_agent_ids raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            determine_interaction_targets(
                agent_id="nonexistent",
                all_agent_ids=ALL_AGENTS,
                round_number=1,
                agent_type="key",
                key_agent_ids=KEY_AGENTS,
            )

    def test_key_agent_ids_none_fallback(self):
        """When key_agent_ids is None, all_agent_ids is used as the pool."""
        targets = determine_interaction_targets(
            agent_id="key_0",
            all_agent_ids=KEY_AGENTS,
            round_number=1,
            agent_type="key",
            key_agent_ids=None,
        )
        assert 2 <= len(targets) <= 3
        assert "key_0" not in targets
        for t in targets:
            assert t in KEY_AGENTS
