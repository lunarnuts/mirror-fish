"""Golden run v2 shared fixtures — deliberation-focused mock provider.

DeliberationMockProvider exercises all 5 M002 success criteria:
1. Position diversity (3+ clusters)
2. Opinion drift (2+ agents change stance)
3. Cross-agent references
4. Event injection routing
5. Confidence evolution (0.3–0.9 range)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mirrorfish.config import SimulationConfig
from mirrorfish.models import AgentPersona, Opinion
from mirrorfish.providers.base import LLMResponse
from mirrorfish.providers.mock import MockProvider

if TYPE_CHECKING:
    from mirrorfish.models import AgentTask


# ---------------------------------------------------------------------------
# Agent IDs
# ---------------------------------------------------------------------------

KEY_AGENTS = [f"key-{i}" for i in range(1, 6)]
CROWD_AGENTS = [f"crowd-{i}" for i in range(1, 6)]
ALL_AGENTS = KEY_AGENTS + CROWD_AGENTS

# ---------------------------------------------------------------------------
# Position definitions — 3 camps: pro, anti, neutral
# Camp assignments: key-1/key-2 pro, key-3/key-4 anti, key-5 neutral
# After round 5: key-3 drifts to pro, key-5 drifts to pro
# ---------------------------------------------------------------------------

_POSITIONS_EARLY = {
    "key-1": "strongly supports transformative AI integration in development",
    "key-2": "advocates rapid adoption of AI coding assistants",
    "key-3": "opposes unrestricted AI tool deployment in production",
    "key-4": "warns about dependency risks from AI code generation",
    "key-5": "remains undecided on net benefits of AI tools",
}

_POSITIONS_LATE = {
    "key-1": "strongly supports transformative AI integration in development",
    "key-2": "advocates rapid adoption of AI coding assistants",
    "key-3": "now cautiously supports AI tools with proper guardrails",  # DRIFT
    "key-4": "warns about dependency risks from AI code generation",
    "key-5": "leans toward supporting AI tools after reviewing evidence",  # DRIFT
}

# Confidence values — divergent range 0.3-0.9
_CONFIDENCES_EARLY = {
    "key-1": 0.85,
    "key-2": 0.75,
    "key-3": 0.80,
    "key-4": 0.70,
    "key-5": 0.35,
}

_CONFIDENCES_LATE = {
    "key-1": 0.90,
    "key-2": 0.80,
    "key-3": 0.55,  # drops during drift
    "key-4": 0.75,
    "key-5": 0.60,  # rises during drift
}

# Cross-agent influence mapping (who each agent cites)
_INFLUENCES = {
    "key-1": "key-2, key-5",
    "key-2": "key-1, key-3",
    "key-3": "key-1, key-4, key-5",
    "key-4": "key-3, key-5",
    "key-5": "key-1, key-3, key-4",
}

# Crowd positions (simple pro/anti/neutral spread)
_CROWD_POSITIONS_EARLY = {
    "crowd-1": "generally supports AI tools for productivity gains",
    "crowd-2": "opposes AI tools due to quality concerns in output",
    "crowd-3": "neutral on AI tools and waiting for more evidence",
    "crowd-4": "supports AI tools but wants human oversight always",
    "crowd-5": "opposes widespread AI tool adoption without standards",
}

_CROWD_POSITIONS_LATE = {
    "crowd-1": "generally supports AI tools for productivity gains",
    "crowd-2": "now accepts AI tools with quality checks in place",  # drift
    "crowd-3": "leans toward supporting AI tools after new evidence",  # drift
    "crowd-4": "supports AI tools but wants human oversight always",
    "crowd-5": "opposes widespread AI tool adoption without standards",
}

_CROWD_CONFIDENCES_EARLY = {
    "crowd-1": 0.65,
    "crowd-2": 0.70,
    "crowd-3": 0.40,
    "crowd-4": 0.60,
    "crowd-5": 0.75,
}

_CROWD_CONFIDENCES_LATE = {
    "crowd-1": 0.70,
    "crowd-2": 0.50,
    "crowd-3": 0.55,
    "crowd-4": 0.65,
    "crowd-5": 0.72,
}

# ---------------------------------------------------------------------------
# Stance labels for stance_extractor mock responses
# Each label MUST be exactly 5-10 words
# ---------------------------------------------------------------------------

_STANCE_LABELS_EARLY = {
    "key-1": "strongly supports transformative AI integration in development",
    "key-2": "advocates rapid adoption of AI coding tools",
    "key-3": "opposes unrestricted AI deployment in production environments",
    "key-4": "warns about dependency risks from AI generation",
    "key-5": "remains undecided about net benefits of AI",
    "crowd-1": "generally supports AI tools for productivity gains",
    "crowd-2": "opposes AI tools due to quality concerns",
    "crowd-3": "neutral on AI tools waiting for more evidence",
    "crowd-4": "supports AI tools but wants human oversight",
    "crowd-5": "opposes widespread AI adoption without proper standards",
}

_STANCE_LABELS_LATE = {
    "key-1": "strongly supports transformative AI integration in development",
    "key-2": "advocates rapid adoption of AI coding tools",
    "key-3": "cautiously supports AI tools with proper guardrails",  # changed
    "key-4": "warns about dependency risks from AI generation",
    "key-5": "leans toward supporting AI tools after evidence review",  # changed
    "crowd-1": "generally supports AI tools for productivity gains",
    "crowd-2": "now accepts AI tools with quality checks",  # changed
    "crowd-3": "leans toward supporting AI after new evidence",  # changed
    "crowd-4": "supports AI tools but wants human oversight",
    "crowd-5": "opposes widespread AI adoption without proper standards",
}

# Drift threshold: labels change after round 5
_DRIFT_ROUND = 5


# ---------------------------------------------------------------------------
# DeliberationMockProvider
# ---------------------------------------------------------------------------


class DeliberationMockProvider(MockProvider):
    """Mock provider exercising all 5 M002 deliberation success criteria.

    Deterministic: same (agent_id, round_number) always produces the same
    response. Routes by work_item.agent_id:
    - 'stance_extractor' → stance label lines
    - 'event_injector' → event text with citation
    - key-N → structured OPINION/CONFIDENCE/REASONING/INFLUENCES/SPEECH
    - crowd-N → batch format with AGENT: delimiters
    - pipeline agents → delegate to base MockProvider
    """

    async def generate(self, task: "AgentTask") -> LLMResponse:
        """Route by agent_id for deterministic structured responses."""
        self.calls.append(task)

        work_item = task.work_item
        agent_id = work_item.agent_id
        round_number = work_item.round_number

        # Pipeline agents — delegate to base MockProvider
        if agent_id in ("seed_agent", "research_agent", "persona_generator"):
            self.calls.pop()
            return await super().generate(task)

        # Stance extractor — return agent_id: label lines
        if agent_id == "stance_extractor":
            content = self._stance_response(round_number)
        # Event injector — return event text
        elif agent_id == "event_injector":
            content = self._event_response(round_number)
        # Key agents
        elif agent_id in KEY_AGENTS:
            content = self._key_agent_response(agent_id, round_number)
        # Crowd agents (batch)
        elif agent_id.startswith("crowd-"):
            agent_ids = work_item.payload.get("agent_ids", [agent_id])
            content = self._crowd_batch_response(agent_ids, round_number)
        else:
            # Unknown agent — fallback
            content = f"mock_response:agent={agent_id},round={round_number}"

        return LLMResponse(
            content=content,
            model="deliberation-mock-v2",
            input_tokens=len(task.context.split()) + len(task.system_prompt.split()),
            output_tokens=len(content.split()),
            latency_ms=0.0,
            raw_response=None,
        )

    def _stance_response(self, round_number: int) -> str:
        """Return stance labels for all agents. Labels shift after round 5."""
        labels = _STANCE_LABELS_LATE if round_number > _DRIFT_ROUND else _STANCE_LABELS_EARLY
        lines = []
        for agent_id in ALL_AGENTS:
            lines.append(f"{agent_id}: {labels[agent_id]}")
        return "\n".join(lines)

    def _event_response(self, round_number: int) -> str:
        """Return a plausible event proposal with citation."""
        return (
            "Major industry report reveals surprising findings about AI coding tools "
            f"in round {round_number} showing productivity gains of 40% "
            "but quality concerns remain unresolved "
            "[Source](https://example.com/ai-coding-report-2025)"
        )

    def _key_agent_response(self, agent_id: str, round_number: int) -> str:
        """Return structured key agent response with position diversity."""
        is_late = round_number > _DRIFT_ROUND
        positions = _POSITIONS_LATE if is_late else _POSITIONS_EARLY
        confidences = _CONFIDENCES_LATE if is_late else _CONFIDENCES_EARLY

        position = positions[agent_id]
        confidence = confidences[agent_id]
        influences = _INFLUENCES[agent_id]

        return (
            f"OPINION: {position}\n"
            f"CONFIDENCE: {confidence}\n"
            f"REASONING: Based on evidence analysis in round {round_number}, "
            f"considering multiple perspectives from peer agents\n"
            f"INFLUENCES: {influences}\n"
            f"SPEECH: I believe my position is well-supported by the discussion so far"
        )

    def _crowd_batch_response(self, agent_ids: list[str], round_number: int) -> str:
        """Return batch-format crowd responses with AGENT: delimiters."""
        is_late = round_number > _DRIFT_ROUND
        positions = _CROWD_POSITIONS_LATE if is_late else _CROWD_POSITIONS_EARLY
        confidences = _CROWD_CONFIDENCES_LATE if is_late else _CROWD_CONFIDENCES_EARLY

        blocks: list[str] = []
        for aid in agent_ids:
            position = positions.get(aid, "supports the general consensus on AI tools")
            confidence = confidences.get(aid, 0.55)
            blocks.append(
                f"AGENT:{aid}\n"
                f"OPINION: {position}\n"
                f"CONFIDENCE: {confidence}\n"
                f"REASONING: Following the broader discussion trends in round {round_number}\n"
                f"INFLUENCES: key-1, key-2\n"
                f"SPEECH: I align with the emerging consensus on this topic"
            )
        return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def deliberation_provider() -> DeliberationMockProvider:
    """Deterministic mock provider exercising all M002 deliberation criteria."""
    return DeliberationMockProvider()


@pytest.fixture
def deliberation_config(tmp_path) -> SimulationConfig:
    """SimulationConfig tuned for golden run v2 deliberation test.

    10 rounds, high convergence_threshold (0.95) to prevent early stop,
    event_rounds=[5] to trigger mid-simulation event injection.
    """
    return SimulationConfig(
        provider="mock",
        key_agent_count=5,
        crowd_agent_count=5,
        crowd_batch_size=5,
        max_rounds=10,
        convergence_threshold=0.95,
        convergence_rounds=3,
        event_rounds=[5],
        event_stability_threshold=3,
        output_dir=str(tmp_path / "golden_v2_output"),
    )


@pytest.fixture
def deliberation_personas() -> dict[str, AgentPersona]:
    """10 AgentPersona objects covering key and crowd agents with diverse roles."""
    personas = {}

    # Key agents — diverse expert roles
    key_roles = [
        ("key-1", "Dr. Sarah Chen", "AI Research Lead",
         "Senior AI researcher at a major tech company with 15 years experience",
         ["analytical", "optimistic", "evidence-driven"]),
        ("key-2", "Marcus Rivera", "Software Engineering Director",
         "Director of engineering who has integrated AI tools across 200-person org",
         ["pragmatic", "data-oriented", "early-adopter"]),
        ("key-3", "Prof. Elena Volkov", "Computer Science Professor",
         "Tenured professor studying software quality and AI-generated code risks",
         ["skeptical", "methodical", "rigorous"]),
        ("key-4", "James Okonkwo", "Security Architect",
         "Principal security architect concerned about AI-introduced vulnerabilities",
         ["cautious", "detail-oriented", "risk-aware"]),
        ("key-5", "Aisha Patel", "Technology Policy Analyst",
         "Policy analyst evaluating AI tools from regulatory and ethical perspectives",
         ["balanced", "policy-focused", "deliberative"]),
    ]

    for agent_id, name, role, background, traits in key_roles:
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=name,
            role=role,
            background=background,
            traits=traits,
        )

    # Crowd agents — general public perspectives
    crowd_roles = [
        ("crowd-1", "Taylor Brooks", "Junior Developer",
         "Two years into career, uses AI tools daily for code completion",
         ["enthusiastic", "practical"]),
        ("crowd-2", "Jordan Lee", "QA Engineer",
         "Quality assurance lead who has seen AI-generated code increase bug rates",
         ["critical", "quality-focused"]),
        ("crowd-3", "Casey Morgan", "Product Manager",
         "Product manager evaluating whether to mandate AI tools for the team",
         ["neutral", "outcome-oriented"]),
        ("crowd-4", "Riley Chen", "Senior Developer",
         "Experienced developer who uses AI tools selectively with careful review",
         ["measured", "experienced"]),
        ("crowd-5", "Sam Williams", "Tech Lead",
         "Team lead who blocked AI tool adoption after code quality incidents",
         ["protective", "standards-driven"]),
    ]

    for agent_id, name, role, background, traits in crowd_roles:
        personas[agent_id] = AgentPersona(
            id=agent_id,
            name=name,
            role=role,
            background=background,
            traits=traits,
        )

    return personas
