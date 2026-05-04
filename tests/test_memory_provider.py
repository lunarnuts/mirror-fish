"""Tests for mirrorfish.memory.provider — async memory provider factory."""

from __future__ import annotations

import pytest

from mirrorfish.memory.provider import create_memory_provider, format_agent_memory
from mirrorfish.memory.schemas import AgentMemory, RoundMemory, estimate_tokens
from mirrorfish.memory.sliding_window import SlidingWindow
from mirrorfish.memory.store import MemoryStore
from mirrorfish.models import Opinion


@pytest.fixture
def tmp_store(tmp_path):
    """Create a MemoryStore backed by a temporary directory."""
    return MemoryStore(str(tmp_path))


@pytest.fixture
def window():
    """Default SlidingWindow with 5-round window, 4000 token budget."""
    return SlidingWindow(window_size=5, token_budget=4000)


# ------------------------------------------------------------------
# Test: Returns "" for round 1
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_empty_for_round_1(tmp_store, window):
    """Round 1 has no prior rounds — should return empty string."""
    provider = create_memory_provider(tmp_store, window)
    result = await provider("agent_001", 1)
    assert result == ""


@pytest.mark.asyncio
async def test_returns_empty_for_round_0(tmp_store, window):
    """Edge case: round 0 should also return empty."""
    provider = create_memory_provider(tmp_store, window)
    result = await provider("agent_001", 0)
    assert result == ""


# ------------------------------------------------------------------
# Test: Returns formatted string for round 5 with 4 prior rounds
# ------------------------------------------------------------------


def _make_round(agent_id: str, round_number: int) -> RoundMemory:
    """Helper: create a RoundMemory with realistic content."""
    return RoundMemory(
        agent_id=agent_id,
        round_number=round_number,
        opinion=Opinion(
            position=f"Position at round {round_number}",
            confidence=0.5 + round_number * 0.1,
            reasoning=f"Reasoning for round {round_number}",
        ),
        interactions=[
            f"Discussed with agent_00{round_number}",
            f"Observed agent_00{round_number + 1}",
        ],
        raw_context=f"Full context from round {round_number}",
    )


@pytest.mark.asyncio
async def test_returns_formatted_for_round_5(tmp_store, window):
    """With 4 prior rounds stored, round 5 should return formatted memory."""
    agent_id = "agent_001"

    # Write 4 rounds to store
    for rn in range(1, 5):
        tmp_store.write_round(_make_round(agent_id, rn))

    provider = create_memory_provider(tmp_store, window)
    result = await provider(agent_id, 5)

    # Should contain formatted content
    assert result != ""
    # Should mention prior round opinions
    assert "Position at round" in result
    # Should contain round numbers
    assert "Round 1" in result or "Round 2" in result
    # Should contain interactions
    assert "Discussed with" in result or "Interactions:" in result


@pytest.mark.asyncio
async def test_formatted_output_contains_opinion_evolution(tmp_store, window):
    """Verify that memory includes opinion evolution when rounds exceed window."""
    agent_id = "agent_002"

    # Write 7 rounds — exceeds default window_size=5
    for rn in range(1, 8):
        tmp_store.write_round(_make_round(agent_id, rn))

    provider = create_memory_provider(tmp_store, window)
    result = await provider(agent_id, 8)

    # Should have summary section (old rounds get summarized)
    assert "Prior Context" in result or "Opinion evolution" in result or "Opinion" in result
    # Should have recent rounds section
    assert "Recent Rounds" in result


# ------------------------------------------------------------------
# Test: Respects token budget (large content fits within 4000 tokens)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_respects_token_budget(tmp_store, window):
    """Even with large content, output stays within 4000-token budget."""
    agent_id = "agent_big"

    # Write 20 rounds with large raw_context (each ~2000 chars = ~500 tokens)
    for rn in range(1, 21):
        big_round = RoundMemory(
            agent_id=agent_id,
            round_number=rn,
            opinion=Opinion(
                position="A" * 200,
                confidence=0.8,
                reasoning="B" * 500,
            ),
            interactions=[f"Long interaction description {'C' * 200}"],
            raw_context="D" * 2000,
        )
        tmp_store.write_round(big_round)

    provider = create_memory_provider(tmp_store, window)
    result = await provider(agent_id, 21)

    # Token estimate of the result should be within budget
    # The SlidingWindow enforces 4000 tokens, but format_agent_memory
    # adds some formatting overhead. Allow reasonable margin.
    token_count = estimate_tokens(result)
    # Should be under 5000 tokens (4000 budget + formatting overhead)
    assert token_count < 5000, f"Token count {token_count} exceeds safe limit"


# ------------------------------------------------------------------
# Test: Returns "" when MemoryStore raises an exception
# ------------------------------------------------------------------


class BrokenStore(MemoryStore):
    """Store that always raises on read operations."""

    def read_all_rounds(self, agent_id: str) -> list[RoundMemory]:
        raise IOError("Disk failure simulation")

    def read_summary(self, agent_id: str) -> str | None:
        raise IOError("Disk failure simulation")


@pytest.mark.asyncio
async def test_returns_empty_on_store_exception(tmp_path, window):
    """Any store exception should be caught, log WARNING, return ''."""
    broken_store = BrokenStore(str(tmp_path))
    provider = create_memory_provider(broken_store, window)

    # Should NOT raise — returns empty string
    result = await provider("agent_crash", 5)
    assert result == ""


@pytest.mark.asyncio
async def test_returns_empty_on_store_exception_logs_warning(
    tmp_path, window, caplog
):
    """Verify WARNING is logged when store raises."""
    import logging

    broken_store = BrokenStore(str(tmp_path))
    provider = create_memory_provider(broken_store, window)

    with caplog.at_level(logging.WARNING, logger="mirrorfish.memory.provider"):
        result = await provider("agent_crash", 3)

    assert result == ""
    assert "Memory retrieval failed" in caplog.text
    assert "agent_crash" in caplog.text


# ------------------------------------------------------------------
# Test: Formats AgentMemory with opinion evolution and interaction summaries
# ------------------------------------------------------------------


def test_format_agent_memory_empty():
    """Empty memory should format to empty string."""
    memory = AgentMemory(
        agent_id="agent_001",
        rounds=[],
        summary="",
        total_rounds_seen=0,
        token_count=0,
    )
    result = format_agent_memory(memory)
    assert result == ""


def test_format_agent_memory_with_summary_and_rounds():
    """Format includes summary and recent round detail."""
    rounds = [
        RoundMemory(
            agent_id="agent_001",
            round_number=4,
            opinion=Opinion(
                position="Strongly agree",
                confidence=0.9,
                reasoning="Evidence is compelling",
            ),
            interactions=["Debated with agent_002", "Observed agent_003"],
            raw_context="Round 4 full context here",
        ),
        RoundMemory(
            agent_id="agent_001",
            round_number=5,
            opinion=Opinion(
                position="Still agree",
                confidence=0.85,
                reasoning="Counter-arguments were weak",
            ),
            interactions=["Responded to agent_004"],
            raw_context="Round 5 full context here",
        ),
    ]

    memory = AgentMemory(
        agent_id="agent_001",
        rounds=rounds,
        summary="Opinion evolution: 'Neutral' (conf 0.5, round 1) → 'Agree' (conf 0.8, round 3)\nInteractions: Debated with agent_002; Observed agent_003",
        total_rounds_seen=5,
        token_count=200,
    )

    result = format_agent_memory(memory)

    # Should contain summary section
    assert "Prior Context" in result
    assert "Opinion evolution" in result

    # Should contain recent rounds
    assert "Recent Rounds" in result
    assert "Round 4" in result
    assert "Round 5" in result

    # Should contain opinions
    assert "Strongly agree" in result
    assert "Still agree" in result

    # Should contain interactions
    assert "Debated with agent_002" in result
    assert "Responded to agent_004" in result


def test_format_agent_memory_with_rounds_only():
    """Rounds-only formatting when no summary exists."""
    rounds = [
        RoundMemory(
            agent_id="agent_x",
            round_number=1,
            opinion=Opinion(
                position="Undecided",
                confidence=0.3,
                reasoning="Need more info",
            ),
            interactions=[],
            raw_context="",
        ),
    ]

    memory = AgentMemory(
        agent_id="agent_x",
        rounds=rounds,
        summary="",
        total_rounds_seen=1,
        token_count=20,
    )

    result = format_agent_memory(memory)

    # No summary section
    assert "Prior Context" not in result
    # Has round info
    assert "Round 1" in result
    assert "Undecided" in result


# ------------------------------------------------------------------
# Test: Provider returns empty when no prior rounds exist for agent
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_empty_when_no_prior_rounds(tmp_store, window):
    """If agent has no stored rounds, provider returns ''."""
    provider = create_memory_provider(tmp_store, window)
    result = await provider("nonexistent_agent", 5)
    assert result == ""


# ------------------------------------------------------------------
# Test: Info log with token count
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_logs_info_with_token_count(tmp_store, window, caplog):
    """Provider should log INFO with token count after successful load."""
    import logging

    agent_id = "agent_log"
    tmp_store.write_round(_make_round(agent_id, 1))
    tmp_store.write_round(_make_round(agent_id, 2))

    provider = create_memory_provider(tmp_store, window)

    with caplog.at_level(logging.INFO, logger="mirrorfish.memory.provider"):
        result = await provider(agent_id, 3)

    assert result != ""
    assert "Memory loaded" in caplog.text
    assert "agent_log" in caplog.text
    assert "tokens=" in caplog.text
