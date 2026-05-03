"""Tests for agent memory store — round-trip fidelity and edge cases."""

import pytest

from mirrorfish.memory.schemas import AgentMemory, RoundMemory, estimate_tokens
from mirrorfish.memory.store import MemoryStore
from mirrorfish.models import Opinion


@pytest.fixture
def store(tmp_path):
    """Create a MemoryStore backed by a temporary directory."""
    return MemoryStore(str(tmp_path))


@pytest.fixture
def sample_round():
    """A fully-populated RoundMemory instance."""
    return RoundMemory(
        agent_id="agent-01",
        round_number=3,
        opinion=Opinion(position="agree", confidence=0.85, reasoning="evidence supports"),
        interactions=["spoke with agent-02", "debated with agent-03"],
        state_changes={"confidence_delta": 0.1, "new_info": True},
        raw_context="Full context from round 3 discussion.",
    )


class TestWriteAndReadRound:
    def test_write_and_read_round(self, store, sample_round):
        """Write a RoundMemory, read it back, assert equality."""
        store.write_round(sample_round)
        result = store.read_round("agent-01", 3)
        assert result == sample_round

    def test_read_missing_round_returns_none(self, store):
        """Non-existent round returns None."""
        result = store.read_round("agent-01", 999)
        assert result is None


class TestReadAllRoundsSorted:
    def test_read_all_rounds_sorted(self, store):
        """Write rounds out of order, read_all returns sorted by round_number."""
        rounds = [
            RoundMemory(agent_id="agent-01", round_number=5, raw_context="r5"),
            RoundMemory(agent_id="agent-01", round_number=2, raw_context="r2"),
            RoundMemory(agent_id="agent-01", round_number=8, raw_context="r8"),
        ]
        for r in rounds:
            store.write_round(r)

        result = store.read_all_rounds("agent-01")
        assert [r.round_number for r in result] == [2, 5, 8]


class TestSummary:
    def test_write_and_read_summary(self, store):
        """Round-trip summary text."""
        store.write_summary("agent-01", "Agent formed strong opinions by round 5.")
        result = store.read_summary("agent-01")
        assert result == "Agent formed strong opinions by round 5."

    def test_read_missing_summary_returns_none(self, store):
        """No summary file returns None."""
        result = store.read_summary("nonexistent-agent")
        assert result is None


class TestEstimateTokens:
    def test_estimate_tokens(self):
        """Verify character-based approximation."""
        assert estimate_tokens("") == 0
        assert estimate_tokens("abcd") == 1  # 4 chars // 4 = 1
        assert estimate_tokens("a" * 100) == 25  # 100 // 4 = 25
        assert estimate_tokens("hello world") == 2  # 11 // 4 = 2


class TestNegativeCases:
    """Negative tests: malformed inputs and boundary conditions."""

    def test_read_round_nonexistent_agent(self, store):
        """read_round with non-existent agent_id returns None, not crash."""
        result = store.read_round("totally-fake-agent", 1)
        assert result is None

    def test_read_all_rounds_nonexistent_agent(self, store):
        """read_all_rounds with non-existent agent returns empty list."""
        result = store.read_all_rounds("no-such-agent")
        assert result == []

    def test_boundary_empty_interactions(self, store):
        """Empty interactions list serializes/deserializes correctly."""
        mem = RoundMemory(agent_id="a1", round_number=1, interactions=[])
        store.write_round(mem)
        result = store.read_round("a1", 1)
        assert result is not None
        assert result.interactions == []

    def test_boundary_none_opinion(self, store):
        """None opinion serializes/deserializes correctly."""
        mem = RoundMemory(agent_id="a1", round_number=2, opinion=None)
        store.write_round(mem)
        result = store.read_round("a1", 2)
        assert result is not None
        assert result.opinion is None

    def test_boundary_empty_raw_context(self, store):
        """Empty raw_context serializes/deserializes correctly."""
        mem = RoundMemory(agent_id="a1", round_number=3, raw_context="")
        store.write_round(mem)
        result = store.read_round("a1", 3)
        assert result is not None
        assert result.raw_context == ""
