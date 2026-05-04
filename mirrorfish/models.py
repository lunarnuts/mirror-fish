"""Core domain models for mirrorfish simulations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Opinion(BaseModel):
    """An agent's position on the simulation topic."""

    position: str
    confidence: float
    reasoning: str


class AgentPersona(BaseModel):
    """Defines an agent's identity and starting disposition."""

    id: str
    name: str
    role: str
    background: str
    traits: list[str]
    initial_opinion: Opinion | None = None
    initial_stance: str | None = None
    biases: str | None = None
    influence_factors: str | None = None


class WorkItem(BaseModel):
    """Unit of work dispatched to the worker pool."""

    id: str
    agent_id: str
    round_number: int
    task_type: Literal["key", "crowd"]
    payload: dict
    priority: int = 0


class AgentTask(BaseModel):
    """A fully-resolved task ready for LLM execution."""

    work_item: WorkItem
    context: str
    system_prompt: str


class RoundState(BaseModel):
    """Snapshot of simulation state after a round completes."""

    round_number: int
    completed_tasks: int
    total_tasks: int
    opinions: dict[str, Opinion]
    convergence_score: float | None = None
    stance_labels: dict[str, str] | None = None
    events: list[str] | None = None
