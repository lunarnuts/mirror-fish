"""Golden run shared fixtures — deterministic mock provider and simulation config.

GoldenMockProvider extends MockProvider with structured simulation responses
that converge starting at round 4, enabling deterministic convergence detection.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.pipeline.search import MockSearchProvider
from mirrorfish.providers.base import LLMResponse
from mirrorfish.providers.mock import MockProvider

if TYPE_CHECKING:
    from mirrorfish.models import AgentTask


# ---------------------------------------------------------------------------
# Convergent response generators
# ---------------------------------------------------------------------------

_CONVERGENT_POSITION = "supports the proposal strongly"
_DIVERGENT_POSITIONS = [
    "opposes the proposal",
    "is neutral on the proposal",
    "tentatively supports the proposal",
    "has reservations about the proposal",
]


def _key_response(agent_id: str, round_number: int, convergent: bool) -> str:
    """Generate a structured key agent response.

    After round 4, all agents converge to the same position so
    ConvergenceDetector sees a cluster fraction >= threshold.
    """
    if convergent:
        position = _CONVERGENT_POSITION
        confidence = "0.85"
    else:
        # Vary by agent index to keep positions divergent
        idx = hash(agent_id) % len(_DIVERGENT_POSITIONS)
        position = _DIVERGENT_POSITIONS[idx]
        confidence = f"0.{50 + round_number * 5}"

    return (
        f"OPINION: {position}\n"
        f"CONFIDENCE: {confidence}\n"
        f"REASONING: Analysis of evidence in round {round_number}\n"
        f"INFLUENCES: key-1, key-2\n"
        f"SPEECH: I believe the proposal has merit"
    )


def _batch_response(agent_ids: list[str], round_number: int, convergent: bool) -> str:
    """Generate a structured batch crowd response."""
    blocks: list[str] = []
    for aid in agent_ids:
        if convergent:
            position = _CONVERGENT_POSITION
            confidence = "0.80"
        else:
            idx = hash(aid) % len(_DIVERGENT_POSITIONS)
            position = _DIVERGENT_POSITIONS[idx]
            confidence = f"0.{45 + round_number * 3}"

        blocks.append(
            f"AGENT:{aid}\n"
            f"OPINION: {position}\n"
            f"CONFIDENCE: {confidence}\n"
            f"REASONING: Following key agent signals in round {round_number}\n"
            f"INFLUENCES: key-1\n"
            f"SPEECH: I agree with the direction"
        )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# GoldenMockProvider
# ---------------------------------------------------------------------------


class GoldenMockProvider(MockProvider):
    """Mock provider with convergent structured responses from round 4 onward.

    Handles ALL task types:
    - seed_agent, research_agent, persona_generator → delegates to MockProvider
    - key, crowd → returns structured responses with convergence from round 4+
    """

    def __init__(self) -> None:
        super().__init__()
        self._convergence_start_round = 4

    async def generate(self, task: "AgentTask") -> LLMResponse:
        """Route by agent_id / task_type for deterministic behavior."""
        self.calls.append(task)

        work_item = task.work_item

        # Pipeline agent tasks — delegate to base MockProvider logic
        if work_item.agent_id in ("seed_agent", "research_agent", "persona_generator"):
            # Remove from calls to avoid double-counting (super will re-append)
            self.calls.pop()
            return await super().generate(task)

        # Simulation tasks — structured responses with convergence logic
        convergent = work_item.round_number >= self._convergence_start_round

        if work_item.task_type == "key":
            content = _key_response(work_item.agent_id, work_item.round_number, convergent)
        else:
            # Crowd batch
            agent_ids = work_item.payload.get("agent_ids", [work_item.agent_id])
            content = _batch_response(agent_ids, work_item.round_number, convergent)

        return LLMResponse(
            content=content,
            model="golden-mock-v1",
            input_tokens=len(task.context.split()) + len(task.system_prompt.split()),
            output_tokens=len(content.split()),
            latency_ms=0.0,
            raw_response=None,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def golden_config(tmp_path) -> SimulationConfig:
    """SimulationConfig tuned for fast deterministic golden run.

    5 key + 5 crowd, max 5 rounds, convergence_threshold=0.35,
    convergence_rounds=2. With convergence starting at round 4,
    the detector fires at rounds 4+5 → stable_count=2 → stop.
    """
    return SimulationConfig(
        provider="mock",
        key_agent_count=5,
        crowd_agent_count=5,
        crowd_batch_size=5,
        max_rounds=5,
        convergence_threshold=0.35,
        convergence_rounds=2,
        output_dir=str(tmp_path / "golden_output"),
    )


@pytest.fixture
def golden_provider() -> GoldenMockProvider:
    """Deterministic mock provider with convergent behavior."""
    return GoldenMockProvider()


@pytest.fixture
def golden_search_provider() -> MockSearchProvider:
    """Mock search provider with default fixtures."""
    return MockSearchProvider()
