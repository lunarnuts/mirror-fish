"""Unit tests for CharacterMaintainer — prompt building and history management."""

from __future__ import annotations

import pytest

from mirrorfish.chat.character import CharacterMaintainer
from mirrorfish.memory.schemas import AgentMemory, RoundMemory
from mirrorfish.models import AgentPersona, Opinion


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def persona() -> AgentPersona:
    return AgentPersona(
        id="agent_alpha",
        name="Dr. Alice Chen",
        role="AI Ethics Researcher",
        background="Professor at MIT specializing in algorithmic fairness",
        traits=["analytical", "cautious", "principled"],
        initial_opinion=Opinion(
            position="AI regulation is necessary but must be nuanced",
            confidence=0.8,
            reasoning="Blanket bans stifle innovation; targeted regulation protects rights",
        ),
    )


@pytest.fixture
def memory_with_rounds() -> AgentMemory:
    return AgentMemory(
        agent_id="agent_alpha",
        rounds=[
            RoundMemory(
                agent_id="agent_alpha",
                round_number=1,
                opinion=Opinion(
                    position="Regulation should focus on high-risk applications",
                    confidence=0.85,
                    reasoning="Evidence from EU AI Act shows targeted approach works",
                ),
                interactions=["Debated with Bob on enforcement mechanisms"],
                state_changes={"stance": "more specific"},
            ),
            RoundMemory(
                agent_id="agent_alpha",
                round_number=2,
                opinion=Opinion(
                    position="Sector-specific regulation with mandatory audits",
                    confidence=0.9,
                    reasoning="Cross-sector discussions revealed audit gaps",
                ),
                interactions=[
                    "Agreed with Carol on audit frameworks",
                    "Challenged Dave's deregulation argument",
                ],
                state_changes={},
            ),
        ],
        summary="Started with broad regulation stance, evolved toward sector-specific approach",
        total_rounds_seen=2,
        token_count=500,
    )


@pytest.fixture
def empty_memory() -> AgentMemory:
    return AgentMemory(
        agent_id="agent_alpha",
        rounds=[],
        summary="",
        total_rounds_seen=0,
        token_count=0,
    )


# ---------------------------------------------------------------------------
# build_system_prompt tests
# ---------------------------------------------------------------------------


class TestBuildSystemPrompt:
    def test_includes_persona_name_and_role(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        assert "Dr. Alice Chen" in prompt
        assert "AI Ethics Researcher" in prompt

    def test_includes_background(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        assert "Professor at MIT" in prompt
        assert "algorithmic fairness" in prompt

    def test_includes_traits(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        assert "analytical" in prompt
        assert "cautious" in prompt
        assert "principled" in prompt

    def test_includes_initial_opinion(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        assert "AI regulation is necessary but must be nuanced" in prompt
        assert "0.8" in prompt

    def test_includes_memory_opinion_evolution(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        # Round 1 opinion
        assert "Regulation should focus on high-risk applications" in prompt
        # Round 2 opinion
        assert "Sector-specific regulation with mandatory audits" in prompt

    def test_includes_memory_interactions(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        assert "Debated with Bob on enforcement mechanisms" in prompt
        assert "Agreed with Carol on audit frameworks" in prompt

    def test_includes_summary_when_present(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        prompt = cm.build_system_prompt()

        assert "broad regulation stance" in prompt
        assert "sector-specific approach" in prompt

    def test_no_memory_section_when_empty(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=empty_memory)
        prompt = cm.build_system_prompt()

        # Should still have persona identity and instructions
        assert "Dr. Alice Chen" in prompt
        assert "Instructions" in prompt
        # Should NOT have memory section header
        assert "Your Simulation Memories" not in prompt


# ---------------------------------------------------------------------------
# format_memory_references tests
# ---------------------------------------------------------------------------


class TestFormatMemoryReferences:
    def test_produces_natural_prose_from_round_memory(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        refs = cm.format_memory_references()

        # Should contain header
        assert "Your Simulation Memories" in refs
        # Should contain round numbers
        assert "round 1" in refs
        assert "round 2" in refs
        # Should read as prose
        assert "you held the position" in refs
        assert "you interacted" in refs

    def test_includes_state_changes(
        self, persona: AgentPersona, memory_with_rounds: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=memory_with_rounds)
        refs = cm.format_memory_references()

        assert "stance became more specific" in refs

    def test_returns_empty_string_when_no_memory(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=empty_memory)
        refs = cm.format_memory_references()
        assert refs == ""


# ---------------------------------------------------------------------------
# add_exchange tests
# ---------------------------------------------------------------------------


class TestAddExchange:
    def test_tracks_conversation_history(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=empty_memory)
        cm.add_exchange("Hello!", "Greetings, I am Dr. Chen.")

        messages = cm.get_messages()
        # system + user + assistant = 3
        assert len(messages) == 3
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "Hello!"
        assert messages[2]["role"] == "assistant"
        assert messages[2]["content"] == "Greetings, I am Dr. Chen."

    def test_multiple_exchanges_accumulate(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=empty_memory)
        cm.add_exchange("Hi", "Hello")
        cm.add_exchange("How are you?", "Well, thank you.")

        messages = cm.get_messages()
        # system + 4 history messages
        assert len(messages) == 5


# ---------------------------------------------------------------------------
# get_messages tests
# ---------------------------------------------------------------------------


class TestGetMessages:
    def test_returns_system_prompt_as_first_message(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        cm = CharacterMaintainer(persona=persona, memory=empty_memory)
        messages = cm.get_messages()

        assert len(messages) >= 1
        assert messages[0]["role"] == "system"
        assert "Dr. Alice Chen" in messages[0]["content"]

    def test_trims_oldest_exchanges_when_over_budget(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        # Use a very small token budget to force trimming
        cm = CharacterMaintainer(persona=persona, memory=empty_memory, token_budget=500)

        # Add several exchanges to exceed budget
        for i in range(20):
            cm.add_exchange(
                f"Question {i} with some padding to increase token count significantly",
                f"Answer {i} with additional verbose content to consume more tokens in budget",
            )

        messages = cm.get_messages()

        # Should have system + some trimmed history (not all 40 messages)
        assert messages[0]["role"] == "system"
        # Should have fewer than all 40 history messages
        assert len(messages) < 41
        # But should still have SOME history (the most recent)
        assert len(messages) > 1

    def test_preserves_most_recent_exchanges(
        self, persona: AgentPersona, empty_memory: AgentMemory
    ):
        # Small budget to force trimming
        cm = CharacterMaintainer(persona=persona, memory=empty_memory, token_budget=400)

        cm.add_exchange("Old question", "Old answer")
        cm.add_exchange("Middle question", "Middle answer")
        cm.add_exchange("Recent question", "Recent answer")

        messages = cm.get_messages()

        # The most recent exchange should be preserved even after trimming
        contents = [m["content"] for m in messages]
        assert "Recent answer" in contents
