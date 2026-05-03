"""Memory data models for agent state persistence."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from mirrorfish.models import Opinion


class RoundMemory(BaseModel):
    """An agent's memory of a single simulation round."""

    agent_id: str
    round_number: int
    opinion: Opinion | None = None
    interactions: list[str] = []
    state_changes: dict[str, Any] = {}
    raw_context: str = ""


class AgentMemory(BaseModel):
    """Composite memory for an agent across multiple rounds."""

    agent_id: str
    rounds: list[RoundMemory] = []
    summary: str = ""
    total_rounds_seen: int = 0
    token_count: int = 0


def estimate_tokens(text: str) -> int:
    """Approximate token count using character-based heuristic.

    Returns len(text) // 4, a rough approximation of GPT-style
    tokenization for English text.
    """
    return len(text) // 4
