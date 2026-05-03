"""Integration tests for agent memory persistence with sliding window compression."""

from __future__ import annotations

import pytest

from mirrorfish.memory import (
    AgentMemory,
    MemoryStore,
    RoundMemory,
    SlidingWindow,
    estimate_tokens,
)
from mirrorfish.models import Opinion


POSITIONS = ["agree", "disagree", "neutral", "strongly agree", "lean disagree"]
TOPICS = [
    "remote work policy",
    "AI regulation",
    "open-source licensing",
    "climate action priority",
    "education reform",
]


def _synthetic_round(agent_id: str, round_num: int) -> RoundMemory:
    """Generate a synthetic round with realistic, varying content (~200+ chars raw_context)."""
    pos_idx = round_num % len(POSITIONS)
    topic_idx = round_num % len(TOPICS)
    confidence = 0.3 + (round_num % 7) * 0.1  # oscillates 0.3–0.9

    raw = (
        f"Round {round_num}: Agent discussed {TOPICS[topic_idx]} at length. "
        f"They considered multiple perspectives and shifted toward "
        f"'{POSITIONS[pos_idx]}' after hearing arguments from peers. "
        f"Key influence was agent_{(round_num + 1) % 5}'s reasoning about "
        f"long-term consequences. Emotional state: "
        f"{'calm' if round_num % 2 == 0 else 'uncertain'}. "
        f"Confidence adjusted based on new evidence from round {max(1, round_num - 1)}."
    )

    return RoundMemory(
        agent_id=agent_id,
        round_number=round_num,
        opinion=Opinion(
            position=POSITIONS[pos_idx],
            confidence=confidence,
            reasoning=f"After round {round_num} discussion on {TOPICS[topic_idx]}, "
            f"I believe {POSITIONS[pos_idx]} because of evidence presented.",
        ),
        interactions=[
            f"Debated with agent_{(round_num + i) % 5}" for i in range(1, 3)
        ],
        state_changes={
            "mood": "calm" if round_num % 2 == 0 else "uncertain",
            "influence_count": round_num,
        },
        raw_context=raw,
    )


class TestPublicAPIImportable:
    """Verify the public API surface is importable from mirrorfish.memory."""

    def test_public_api_importable(self) -> None:
        from mirrorfish.memory import (
            AgentMemory,
            MemoryStore,
            RoundMemory,
            SlidingWindow,
            estimate_tokens,
        )

        # Verify they are the actual classes/functions, not None
        assert AgentMemory is not None
        assert MemoryStore is not None
        assert RoundMemory is not None
        assert SlidingWindow is not None
        assert callable(estimate_tokens)


class TestFortyRoundBudgetInvariant:
    """Prove the sliding window keeps memory within token budget over 40 rounds."""

    def test_40_round_memory_stays_within_budget(self, tmp_path: object) -> None:
        """Full lifecycle: 40 rounds written, window assembled, budget held."""
        output_dir = str(tmp_path)
        agent_id = "agent_alpha"
        store = MemoryStore(output_dir)
        window = SlidingWindow(window_size=5, token_budget=4000)

        # Write 40 rounds to store
        for round_num in range(1, 41):
            rm = _synthetic_round(agent_id, round_num)
            store.write_round(rm)

        # Read all rounds back and assemble memory
        all_rounds = store.read_all_rounds(agent_id)
        assert len(all_rounds) == 40

        # Get the compressed memory window
        result = window.get_window(all_rounds)

        # Budget invariant: token_count must not exceed 4000
        assert result.token_count <= 4000, (
            f"Token count {result.token_count} exceeds budget 4000"
        )

        # Last 5 rounds are kept raw
        assert len(result.rounds) == 5, (
            f"Expected 5 raw rounds, got {len(result.rounds)}"
        )
        # Verify they are the last 5
        assert result.rounds[0].round_number == 36
        assert result.rounds[-1].round_number == 40

        # Summary exists and references opinion evolution
        assert result.summary, "Summary should be non-empty"
        assert "opinion" in result.summary.lower() or "evolution" in result.summary.lower() or "→" in result.summary, (
            f"Summary should reference opinion evolution, got: {result.summary[:200]}"
        )

        # total_rounds_seen tracks all rounds
        assert result.total_rounds_seen == 40

        # Agent ID preserved
        assert result.agent_id == agent_id

    def test_budget_holds_with_large_raw_context(self, tmp_path: object) -> None:
        """Stress test: 40 rounds with large raw_context still respects budget."""
        output_dir = str(tmp_path)
        agent_id = "agent_stress"
        store = MemoryStore(output_dir)
        window = SlidingWindow(window_size=5, token_budget=4000)

        # Each round has ~800 chars of raw_context (≈200 tokens each)
        for round_num in range(1, 41):
            rm = RoundMemory(
                agent_id=agent_id,
                round_number=round_num,
                opinion=Opinion(
                    position="agree" if round_num % 2 == 0 else "disagree",
                    confidence=0.5 + (round_num % 5) * 0.1,
                    reasoning="x" * 200,  # Large reasoning
                ),
                interactions=[f"interaction_{i}" * 10 for i in range(5)],
                state_changes={"key": "value" * 20},
                raw_context="y" * 800,  # Large raw context
            )
            store.write_round(rm)

        all_rounds = store.read_all_rounds(agent_id)
        result = window.get_window(all_rounds)

        # Budget MUST hold even under stress
        assert result.token_count <= 4000, (
            f"Token count {result.token_count} exceeds budget 4000 under stress"
        )


class TestIncrementalCompression:
    """Verify compression triggers at window boundaries and summary grows."""

    def test_incremental_compression_at_boundaries(self, tmp_path: object) -> None:
        """Compression triggers when rounds exceed window_size."""
        output_dir = str(tmp_path)
        agent_id = "agent_boundary"
        store = MemoryStore(output_dir)
        window = SlidingWindow(window_size=5, token_budget=4000)

        # Write exactly window_size rounds — no compression needed
        for round_num in range(1, 6):
            store.write_round(_synthetic_round(agent_id, round_num))

        all_rounds = store.read_all_rounds(agent_id)
        result = window.get_window(all_rounds)

        # All 5 fit in the window — no summary needed
        assert len(result.rounds) == 5
        assert result.summary == ""
        assert result.total_rounds_seen == 5

        # Write one more round — compression should trigger
        store.write_round(_synthetic_round(agent_id, 6))
        all_rounds = store.read_all_rounds(agent_id)
        assert len(all_rounds) == 6

        result = window.get_window(all_rounds)
        assert len(result.rounds) == 5  # Still 5 raw
        assert result.rounds[0].round_number == 2  # Oldest raw is now round 2
        assert result.summary != ""  # Round 1 is now summarized
        assert result.total_rounds_seen == 6
        assert result.token_count <= 4000

        # Write 10 more rounds — summary should grow but stay in budget
        for round_num in range(7, 17):
            store.write_round(_synthetic_round(agent_id, round_num))

        all_rounds = store.read_all_rounds(agent_id)
        assert len(all_rounds) == 16

        result = window.get_window(all_rounds)
        assert len(result.rounds) == 5
        assert result.rounds[0].round_number == 12
        assert result.total_rounds_seen == 16
        assert result.token_count <= 4000
        # Summary should have more content now (11 old rounds summarized)
        assert len(result.summary) > 0
