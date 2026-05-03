"""Integration tests for AgentChat — persona loading, memory, and LLM conversation."""

from __future__ import annotations

import json

import pytest

from mirrorfish.chat.agent_chat import AgentChat
from mirrorfish.memory.schemas import RoundMemory
from mirrorfish.memory.store import MemoryStore
from mirrorfish.models import AgentPersona, Opinion
from mirrorfish.providers.mock import MockProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MOCK_RESPONSE = "I believe the situation will evolve toward more nuanced regulation."


@pytest.fixture
def sim_dir(tmp_path):
    """Create a minimal simulation output directory with persona + memory."""
    # Write .daemon_personas.json
    persona = AgentPersona(
        id="agent_001",
        name="Dr. Alice Chen",
        role="AI Ethics Researcher",
        background="Professor at MIT specializing in algorithmic fairness",
        traits=["analytical", "cautious", "principled"],
        initial_opinion=Opinion(
            position="AI regulation is necessary",
            confidence=0.8,
            reasoning="Targeted regulation protects rights without stifling innovation",
        ),
    )

    personas_data = {"agent_001": persona.model_dump()}
    personas_path = tmp_path / ".daemon_personas.json"
    personas_path.write_text(json.dumps(personas_data), encoding="utf-8")

    # Write memory rounds via MemoryStore
    store = MemoryStore(str(tmp_path))
    round1 = RoundMemory(
        agent_id="agent_001",
        round_number=1,
        opinion=Opinion(
            position="Regulation should focus on high-risk applications",
            confidence=0.85,
            reasoning="Evidence from EU AI Act shows targeted approach works",
        ),
        interactions=["Debated with Bob on enforcement mechanisms"],
        state_changes={"stance": "more specific"},
    )
    round2 = RoundMemory(
        agent_id="agent_001",
        round_number=2,
        opinion=Opinion(
            position="Sector-specific regulation with mandatory audits",
            confidence=0.9,
            reasoning="Cross-sector discussions revealed audit gaps",
        ),
        interactions=["Agreed with Carol on audit frameworks"],
        state_changes={},
    )
    store.write_round(round1)
    store.write_round(round2)

    return tmp_path


@pytest.fixture
def mock_provider():
    return MockProvider(response_content=MOCK_RESPONSE)


# ---------------------------------------------------------------------------
# AgentChat.load() tests
# ---------------------------------------------------------------------------


class TestAgentChatLoad:
    def test_load_success(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        chat.load()
        # Should not raise — persona and memory loaded successfully
        assert chat._persona is not None
        assert chat._maintainer is not None

    def test_load_raises_when_personas_file_missing(self, tmp_path, mock_provider):
        # tmp_path has no .daemon_personas.json
        chat = AgentChat(output_dir=str(tmp_path), agent_id="agent_001", provider=mock_provider)
        with pytest.raises(FileNotFoundError, match="Personas file not found"):
            chat.load()

    def test_load_raises_when_agent_id_not_found(self, sim_dir, mock_provider):
        chat = AgentChat(
            output_dir=str(sim_dir), agent_id="nonexistent_agent", provider=mock_provider
        )
        with pytest.raises(KeyError, match="not found in personas"):
            chat.load()


# ---------------------------------------------------------------------------
# AgentChat.send_message() tests
# ---------------------------------------------------------------------------


class TestAgentChatSendMessage:
    @pytest.mark.asyncio
    async def test_returns_non_empty_response(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        chat.load()

        response = await chat.send_message("What do you think about AI regulation?")

        assert response == MOCK_RESPONSE
        assert len(response) > 0

    @pytest.mark.asyncio
    async def test_includes_persona_identity_in_system_prompt(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        chat.load()

        await chat.send_message("Hello")

        # MockProvider records all calls
        assert len(mock_provider.calls) == 1
        task = mock_provider.calls[0]
        # System prompt should contain persona identity
        assert "Dr. Alice Chen" in task.system_prompt
        assert "AI Ethics Researcher" in task.system_prompt
        assert "algorithmic fairness" in task.system_prompt

    @pytest.mark.asyncio
    async def test_includes_memory_context_in_task(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        chat.load()

        await chat.send_message("Tell me about the simulation")

        task = mock_provider.calls[0]
        # Context should contain the user message
        assert "Tell me about the simulation" in task.context
        # System prompt should include memory references
        assert "high-risk applications" in task.system_prompt
        assert "Debated with Bob" in task.system_prompt

    @pytest.mark.asyncio
    async def test_conversation_history_grows(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        chat.load()

        await chat.send_message("First question")
        history_1 = chat.get_conversation_history()

        await chat.send_message("Second question")
        history_2 = chat.get_conversation_history()

        # History should grow: each send_message adds user+assistant pair
        assert len(history_2) > len(history_1)
        # Specifically: first call = 2 messages, second call = 4 messages
        assert len(history_1) == 2  # user + assistant
        assert len(history_2) == 4  # 2 * (user + assistant)

    @pytest.mark.asyncio
    async def test_raises_runtime_error_if_not_loaded(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        # Do NOT call load()
        with pytest.raises(RuntimeError, match="load\\(\\) must be called"):
            await chat.send_message("Hello")

    @pytest.mark.asyncio
    async def test_work_item_uses_correct_agent_id(self, sim_dir, mock_provider):
        chat = AgentChat(output_dir=str(sim_dir), agent_id="agent_001", provider=mock_provider)
        chat.load()

        await chat.send_message("Test")

        task = mock_provider.calls[0]
        assert task.work_item.agent_id == "agent_001"
        assert task.work_item.task_type == "key"
        assert task.work_item.payload["type"] == "chat"
