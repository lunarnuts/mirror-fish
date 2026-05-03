"""Mirrorfish — AI agent simulation and lifecycle management."""

__version__ = "0.1.0"

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentTask, RoundState, WorkItem

__all__ = [
    "SimulationConfig",
    "AgentTask",
    "RoundState",
    "WorkItem",
]
