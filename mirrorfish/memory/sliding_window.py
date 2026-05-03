"""Sliding window memory compression with token budget enforcement."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mirrorfish.memory.schemas import AgentMemory, RoundMemory, estimate_tokens


class SlidingWindow:
    """Assembles agent memory context from stored rounds.

    Keeps last N rounds raw, summarizes everything older via rule-based
    extraction, and enforces a fixed token budget on the total output.
    """

    def __init__(self, window_size: int = 5, token_budget: int = 4000) -> None:
        self.window_size = window_size
        self.token_budget = token_budget
        # 40% of budget for summary, 60% for raw rounds
        self.summary_budget = int(token_budget * 0.4)
        self.raw_budget = int(token_budget * 0.6)

    def needs_compression(self, total_rounds: int) -> bool:
        """Return True if total_rounds exceeds the raw window size."""
        return total_rounds > self.window_size

    def get_window(
        self,
        all_rounds: list[RoundMemory],
        summary: str | None = None,
    ) -> AgentMemory:
        """Assemble memory context within token budget.

        Args:
            all_rounds: All rounds stored for this agent (oldest first).
            summary: Pre-existing summary of old rounds, if available.

        Returns:
            AgentMemory with raw rounds, summary, and token_count set.
        """
        if not all_rounds:
            return AgentMemory(
                agent_id="",
                rounds=[],
                summary="",
                total_rounds_seen=0,
                token_count=0,
            )

        agent_id = all_rounds[0].agent_id

        # Split into raw (last N) and old (everything else)
        if len(all_rounds) <= self.window_size:
            raw_rounds = list(all_rounds)
            old_rounds: list[RoundMemory] = []
        else:
            raw_rounds = list(all_rounds[-self.window_size :])
            old_rounds = list(all_rounds[: -self.window_size])

        # Summarize old rounds if needed
        if old_rounds and summary is None:
            summary = self.summarize_old(old_rounds, None)
        elif not old_rounds:
            summary = ""

        # Ensure summary is a string at this point
        if summary is None:
            summary = ""

        # Enforce token budget
        summary, raw_rounds = self._enforce_budget(summary, raw_rounds)

        # Compute final token count
        token_count = self._compute_tokens(summary, raw_rounds)

        return AgentMemory(
            agent_id=agent_id,
            rounds=raw_rounds,
            summary=summary,
            total_rounds_seen=len(all_rounds),
            token_count=token_count,
        )

    def summarize_old(
        self,
        rounds: list[RoundMemory],
        existing_summary: str | None = None,
        summarizer: Callable[[list[RoundMemory], str | None], str] | None = None,
    ) -> str:
        """Produce a summary of old rounds.

        If a custom summarizer is provided, delegates to it. Otherwise
        uses rule-based extraction: opinion evolution, unique interactions,
        and key state changes.

        Args:
            rounds: Rounds to summarize.
            existing_summary: Prior summary to prepend/incorporate.
            summarizer: Optional callable for LLM-based summarization.

        Returns:
            Summary string within the summary token budget.
        """
        if summarizer is not None:
            result = summarizer(rounds, existing_summary)
            return self._truncate_to_budget(result, self.summary_budget)

        parts: list[str] = []

        # Prepend existing summary
        if existing_summary:
            parts.append(existing_summary)

        # Extract opinion evolution
        opinion_text = self._extract_opinion_evolution(rounds)
        if opinion_text:
            parts.append(opinion_text)

        # Extract unique interactions
        interactions_text = self._extract_unique_interactions(rounds)
        if interactions_text:
            parts.append(interactions_text)

        # Extract key state changes
        state_text = self._extract_state_changes(rounds)
        if state_text:
            parts.append(state_text)

        result = "\n".join(parts)
        return self._truncate_to_budget(result, self.summary_budget)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_opinion_evolution(self, rounds: list[RoundMemory]) -> str:
        """Extract opinion evolution: first → last with confidence changes."""
        opinions = [(r.round_number, r.opinion) for r in rounds if r.opinion]
        if not opinions:
            return ""

        first_num, first_op = opinions[0]
        last_num, last_op = opinions[-1]

        if first_op == last_op:
            return (
                f"Opinion (round {first_num}-{last_num}): "
                f"Held '{first_op.position}' at confidence {first_op.confidence:.1f}"
            )

        return (
            f"Opinion evolution: '{first_op.position}' "
            f"(conf {first_op.confidence:.1f}, round {first_num}) → "
            f"'{last_op.position}' "
            f"(conf {last_op.confidence:.1f}, round {last_num})"
        )

    def _extract_unique_interactions(self, rounds: list[RoundMemory]) -> str:
        """Extract deduplicated interactions across rounds."""
        seen: set[str] = set()
        unique: list[str] = []
        for r in rounds:
            for interaction in r.interactions:
                if interaction not in seen:
                    seen.add(interaction)
                    unique.append(interaction)
        if not unique:
            return ""
        return "Interactions: " + "; ".join(unique)

    def _extract_state_changes(self, rounds: list[RoundMemory]) -> str:
        """Extract key state changes across rounds."""
        merged: dict[str, Any] = {}
        for r in rounds:
            merged.update(r.state_changes)
        if not merged:
            return ""
        items = [f"{k}={v}" for k, v in merged.items()]
        return "State: " + ", ".join(items)

    def _compute_tokens(self, summary: str, rounds: list[RoundMemory]) -> int:
        """Compute total token count for summary + raw rounds."""
        total = estimate_tokens(summary)
        for r in rounds:
            total += estimate_tokens(r.raw_context)
            if r.opinion:
                total += estimate_tokens(
                    f"{r.opinion.position} {r.opinion.reasoning}"
                )
            for interaction in r.interactions:
                total += estimate_tokens(interaction)
        return total

    def _enforce_budget(
        self, summary: str, raw_rounds: list[RoundMemory]
    ) -> tuple[str, list[RoundMemory]]:
        """Trim content to stay within token_budget.

        Strategy: first trim raw_context from oldest raw rounds,
        then truncate summary if still over budget.
        """
        current = self._compute_tokens(summary, raw_rounds)
        if current <= self.token_budget:
            return summary, raw_rounds

        # Phase 1: trim raw_context from oldest raw rounds first
        for i in range(len(raw_rounds)):
            if current <= self.token_budget:
                break
            ctx_tokens = estimate_tokens(raw_rounds[i].raw_context)
            if ctx_tokens > 0:
                raw_rounds[i] = raw_rounds[i].model_copy(
                    update={"raw_context": ""}
                )
                current -= ctx_tokens

        # Phase 2: truncate summary if still over
        if current > self.token_budget:
            overage = current - self.token_budget
            # Remove overage tokens from summary (approx 4 chars per token)
            chars_to_remove = overage * 4
            if chars_to_remove >= len(summary):
                summary = ""
            else:
                summary = summary[: len(summary) - chars_to_remove]

        return summary, raw_rounds

    def _truncate_to_budget(self, text: str, budget_tokens: int) -> str:
        """Truncate text to fit within a token budget."""
        if estimate_tokens(text) <= budget_tokens:
            return text
        # budget_tokens * 4 chars ≈ budget_tokens tokens
        max_chars = budget_tokens * 4
        return text[:max_chars]
