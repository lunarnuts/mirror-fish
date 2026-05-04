"""Model and config tests for mirrorfish."""

import json

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentTask, Opinion, RoundState, WorkItem


def test_simulation_config_defaults(default_config: SimulationConfig):
    """SimulationConfig has sensible defaults."""
    assert default_config.provider == "claude"
    assert default_config.model == "claude-sonnet-4-20250514"
    assert default_config.max_concurrency == 5
    assert default_config.convergence_threshold == 0.35
    assert default_config.max_rounds == 10
    assert default_config.key_agent_count == 5
    assert default_config.crowd_agent_count == 10


def test_work_item_creation():
    """WorkItem validates required fields and task_type literal."""
    item = WorkItem(
        id="w-001",
        agent_id="agent-1",
        round_number=1,
        task_type="key",
        payload={"prompt": "test"},
    )
    assert item.id == "w-001"
    assert item.task_type == "key"
    assert item.priority == 0


def test_agent_task_creation():
    """AgentTask composes a WorkItem with execution context."""
    work_item = WorkItem(
        id="w-002",
        agent_id="agent-2",
        round_number=2,
        task_type="crowd",
        payload={},
    )
    task = AgentTask(
        work_item=work_item,
        context="Some background info",
        system_prompt="You are a crowd agent.",
    )
    assert task.work_item.agent_id == "agent-2"
    assert task.context == "Some background info"


def test_round_state_creation():
    """RoundState captures simulation progress."""
    opinion = Opinion(position="agree", confidence=0.8, reasoning="evidence supports it")
    state = RoundState(
        round_number=3,
        completed_tasks=10,
        total_tasks=15,
        opinions={"agent-1": opinion},
    )
    assert state.round_number == 3
    assert state.convergence_score is None
    assert state.opinions["agent-1"].confidence == 0.8


def test_opinion_model():
    """Opinion stores position with confidence in valid range."""
    opinion = Opinion(position="disagree", confidence=0.95, reasoning="strong evidence")
    assert opinion.position == "disagree"
    assert 0.0 <= opinion.confidence <= 1.0


def test_v2_config_defaults():
    """v2 fields have expected defaults and v2_enabled gates them."""
    config = SimulationConfig()
    assert config.v2_enabled is False
    assert config.feed_model == ""
    assert config.feed_attention_budget == 5
    assert config.feed_history_window == 3
    assert config.min_rounds == 3
    assert config.credibility_amplify_boost == 0.05
    assert config.credibility_counter_penalty == 0.03
    assert config.credibility_silence_decay == 0.02
    assert config.credibility_consistency_bonus == 0.04
    assert config.overton_authority_threshold == 0.7
    assert config.coalition_formation_rounds == 2
    assert config.coalition_dissolve_rounds == 2


def test_config_serialization(default_config: SimulationConfig):
    """SimulationConfig round-trips through JSON."""
    json_str = default_config.model_dump_json()
    restored = SimulationConfig.model_validate_json(json_str)
    assert restored == default_config
    # Verify it's valid JSON
    parsed = json.loads(json_str)
    assert parsed["provider"] == "claude"


def test_v2_config_serialization_roundtrip():
    """v2 config fields survive JSON serialization round-trip."""
    config = SimulationConfig(v2_enabled=True, feed_model="gpt-4o", min_rounds=5)
    json_str = config.model_dump_json()
    restored = SimulationConfig.model_validate_json(json_str)
    assert restored.v2_enabled is True
    assert restored.feed_model == "gpt-4o"
    assert restored.min_rounds == 5
    # v2 fields present in serialized JSON
    parsed = json.loads(json_str)
    assert "v2_enabled" in parsed
    assert "credibility_amplify_boost" in parsed
    assert "coalition_formation_rounds" in parsed
