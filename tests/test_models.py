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
    assert default_config.max_rounds == 50
    assert default_config.key_agent_count == 15
    assert default_config.crowd_agent_count == 200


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


def test_config_serialization(default_config: SimulationConfig):
    """SimulationConfig round-trips through JSON."""
    json_str = default_config.model_dump_json()
    restored = SimulationConfig.model_validate_json(json_str)
    assert restored == default_config
    # Verify it's valid JSON
    parsed = json.loads(json_str)
    assert parsed["provider"] == "claude"
