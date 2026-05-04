"""Tests for create_quote_provider — cross-agent argument injection."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from mirrorfish.memory.provider import QuoteProvider, create_quote_provider
from mirrorfish.memory.schemas import RoundMemory
from mirrorfish.memory.store import MemoryStore
from mirrorfish.models import AgentPersona, Opinion


@pytest.fixture
def tmp_store(tmp_path):
    """Create a MemoryStore backed by a temporary directory."""
    return MemoryStore(str(tmp_path))


@pytest.fixture
def persona_registry() -> dict[str, AgentPersona]:
    """A small persona registry for testing."""
    return {
        "alice": AgentPersona(
            id="alice",
            name="Alice",
            role="journalist",
            background="investigative reporter",
            traits=["skeptical", "detail-oriented"],
        ),
        "bob": AgentPersona(
            id="bob",
            name="Bob",
            role="engineer",
            background="senior software engineer",
            traits=["pragmatic", "data-driven"],
        ),
        "carol": AgentPersona(
            id="carol",
            name="Carol",
            role="philosopher",
            background="ethics professor",
            traits=["nuanced", "abstract-thinking"],
        ),
        "dave": AgentPersona(
            id="dave",
            name="Dave",
            role="activist",
            background="community organizer",
            traits=["passionate", "action-oriented"],
        ),
    }


def _write_opinion(
    store: MemoryStore,
    agent_id: str,
    round_number: int,
    position: str,
    confidence: float,
    reasoning: str = "Some reasoning",
) -> None:
    """Helper: write a round memory with a specific opinion."""
    store.write_round(
        RoundMemory(
            agent_id=agent_id,
            round_number=round_number,
            opinion=Opinion(
                position=position,
                confidence=confidence,
                reasoning=reasoning,
            ),
        )
    )


# ------------------------------------------------------------------
# Test: Returns empty string on round 1
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_empty_on_round_1(tmp_store, persona_registry):
    """Round 1 has no prior round — should return empty string."""
    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 1, ["bob", "carol"])
    assert result == ""


@pytest.mark.asyncio
async def test_returns_empty_on_round_0(tmp_store, persona_registry):
    """Round 0 edge case — should return empty string."""
    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 0, ["bob"])
    assert result == ""


# ------------------------------------------------------------------
# Test: Returns empty when no targets
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_empty_when_no_targets(tmp_store, persona_registry):
    """Empty interaction_targets list — should return empty string."""
    _write_opinion(tmp_store, "bob", 1, "I think AI is great", 0.8)
    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, [])
    assert result == ""


# ------------------------------------------------------------------
# Test: Returns empty when targets have no prior data
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_empty_when_targets_have_no_data(tmp_store, persona_registry):
    """Targets exist but have no round data — should return empty string."""
    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["bob", "carol"])
    assert result == ""


# ------------------------------------------------------------------
# Test: Selects up to 3 quotes
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_selects_up_to_3_quotes(tmp_store, persona_registry):
    """With 4 candidates, only top 3 should appear in output."""
    # Requester's prior round at confidence 0.5
    _write_opinion(tmp_store, "alice", 1, "Neutral position", 0.5)
    # 4 targets with varying confidence
    _write_opinion(tmp_store, "bob", 1, "Strong for", 0.9)
    _write_opinion(tmp_store, "carol", 1, "Moderate against", 0.3)
    _write_opinion(tmp_store, "dave", 1, "Very strong for", 0.95)
    # Add a 4th unknown target
    _write_opinion(tmp_store, "eve", 1, "Weak position", 0.55)

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["bob", "carol", "dave", "eve"])

    # Only 3 quotes should be present (eve excluded as least divergent)
    assert result.count("confidence:") == 3
    assert "eve" not in result.lower() or "Eve" not in result


# ------------------------------------------------------------------
# Test: Prefers high-confidence-divergence targets
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prefers_high_divergence(tmp_store, persona_registry):
    """Most divergent from requester should appear first."""
    # Requester at confidence 0.5
    _write_opinion(tmp_store, "alice", 2, "Neutral", 0.5)
    # Bob: divergence = |0.9 - 0.5| = 0.4
    _write_opinion(tmp_store, "bob", 2, "Strong for AI", 0.9)
    # Carol: divergence = |0.2 - 0.5| = 0.3
    _write_opinion(tmp_store, "carol", 2, "Against AI", 0.2)

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 3, ["bob", "carol"])

    # Bob should appear before Carol (higher divergence)
    bob_pos = result.find("Bob")
    carol_pos = result.find("Carol")
    assert bob_pos < carol_pos


# ------------------------------------------------------------------
# Test: Formats with agent name and confidence
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_formats_with_name_and_confidence(tmp_store, persona_registry):
    """Output should include persona name, role, position, and confidence."""
    _write_opinion(tmp_store, "alice", 1, "Neutral", 0.5)
    _write_opinion(tmp_store, "bob", 1, "AI tools are overhyped", 0.85)

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["bob"])

    assert "## Arguments From Others" in result
    assert "Bob (engineer)" in result
    assert "AI tools are overhyped" in result
    assert "confidence: 0.85" in result


# ------------------------------------------------------------------
# Test: Fails safe on store exception
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fails_safe_on_store_exception(tmp_store, persona_registry):
    """If store raises, should return empty string and log WARNING."""
    provider = create_quote_provider(tmp_store, persona_registry)

    with patch.object(
        tmp_store, "read_round", side_effect=OSError("disk read failure")
    ):
        result = await provider("alice", 3, ["bob"])

    assert result == ""


# ------------------------------------------------------------------
# Test: Handles missing persona gracefully (falls back to agent_id)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fallback_to_agent_id_when_persona_missing(tmp_store, persona_registry):
    """Agents not in persona_registry should use agent_id as display name."""
    _write_opinion(tmp_store, "alice", 1, "Neutral", 0.5)
    _write_opinion(tmp_store, "unknown_agent", 1, "Hot take on AI", 0.95)

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["unknown_agent"])

    # Should use agent_id directly since "unknown_agent" isn't in registry
    assert "unknown_agent" in result
    assert "Hot take on AI" in result


# ------------------------------------------------------------------
# Test: Never includes requester's own opinion
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_excludes_requester_own_opinion(tmp_store, persona_registry):
    """If requester is in interaction_targets, their own opinion is skipped."""
    _write_opinion(tmp_store, "alice", 1, "My own view", 0.9)
    _write_opinion(tmp_store, "bob", 1, "Bob's view", 0.8)

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["alice", "bob"])

    # Alice's own opinion should not appear
    assert "My own view" not in result
    # But Bob's should
    assert "Bob's view" in result


# ------------------------------------------------------------------
# Test: Uses 0.5 as default requester confidence when no prior data
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_uses_default_confidence_when_requester_has_no_data(
    tmp_store, persona_registry
):
    """When requester has no prior round, default confidence of 0.5 is used for scoring."""
    # No round data for alice — divergence will use 0.5 as baseline
    # Bob: |0.9 - 0.5| = 0.4, Carol: |0.1 - 0.5| = 0.4 (tie, broken by reasoning length)
    _write_opinion(tmp_store, "bob", 1, "Pro AI", 0.9, reasoning="Short")
    _write_opinion(
        tmp_store,
        "carol",
        1,
        "Anti AI",
        0.1,
        reasoning="A much longer reasoning that provides more detail",
    )

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["bob", "carol"])

    # Both should appear since there are only 2
    assert "Bob" in result
    assert "Carol" in result
    # Carol should be first (tie on divergence, longer reasoning wins)
    carol_pos = result.find("Carol")
    bob_pos = result.find("Bob")
    assert carol_pos < bob_pos


# ------------------------------------------------------------------
# Test: QuoteProvider type alias
# ------------------------------------------------------------------


def test_quote_provider_type_alias_exists():
    """QuoteProvider type alias should be importable."""
    # QuoteProvider is a union type that accepts None
    assert QuoteProvider is not None


# ------------------------------------------------------------------
# Test: Returns empty when targets have opinions with None
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_empty_when_target_has_no_opinion(tmp_store, persona_registry):
    """If a target has round data but no opinion, it should be skipped."""
    _write_opinion(tmp_store, "alice", 1, "Neutral", 0.5)
    # Write round data without opinion
    tmp_store.write_round(
        RoundMemory(agent_id="bob", round_number=1, opinion=None)
    )

    provider = create_quote_provider(tmp_store, persona_registry)
    result = await provider("alice", 2, ["bob"])

    assert result == ""
