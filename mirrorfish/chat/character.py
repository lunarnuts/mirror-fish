"""CharacterMaintainer — builds system prompts from persona and memory, manages chat history."""

from __future__ import annotations

from mirrorfish.memory.schemas import AgentMemory, RoundMemory, estimate_tokens
from mirrorfish.models import AgentPersona


class CharacterMaintainer:
    """Builds LLM system prompts from persona + simulation memory, manages conversation history.

    Responsibilities:
    - Assemble identity layer (name/role/background/traits)
    - Format memory layer (opinion evolution, interactions, key events)
    - Track conversation history and trim oldest exchanges when over budget
    """

    def __init__(
        self,
        persona: AgentPersona,
        memory: AgentMemory,
        token_budget: int = 6000,
    ) -> None:
        self._persona = persona
        self._memory = memory
        self._token_budget = token_budget
        self._history: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_system_prompt(self) -> str:
        """Assemble the full system prompt from identity + memory + behavioral instructions."""
        identity = self._build_identity_layer()
        memory_refs = self.format_memory_references()
        instructions = self._build_behavioral_instructions()

        parts = [identity]
        if memory_refs:
            parts.append(memory_refs)
        parts.append(instructions)
        return "\n\n".join(parts)

    def add_exchange(self, user_msg: str, agent_response: str) -> None:
        """Record a user↔agent exchange in conversation history."""
        self._history.append({"role": "user", "content": user_msg})
        self._history.append({"role": "assistant", "content": agent_response})

    def get_messages(self) -> list[dict[str, str]]:
        """Return system prompt + conversation history, trimmed to fit token budget.

        Trims oldest exchanges (user+assistant pairs) from history
        until the total fits within the token budget.
        """
        system_prompt = self.build_system_prompt()
        system_msg = {"role": "system", "content": system_prompt}

        system_tokens = estimate_tokens(system_prompt)
        remaining_budget = self._token_budget - system_tokens

        # Trim oldest exchanges if over budget
        trimmed_history = list(self._history)
        while trimmed_history and self._history_tokens(trimmed_history) > remaining_budget:
            # Remove oldest pair (user + assistant)
            if len(trimmed_history) >= 2:
                trimmed_history = trimmed_history[2:]
            else:
                trimmed_history = []

        return [system_msg] + trimmed_history

    def format_memory_references(self) -> str:
        """Format AgentMemory into natural prose referencing simulation events."""
        parts: list[str] = []

        # Include summary of older rounds if available
        if self._memory.summary:
            parts.append(f"From your earlier experiences: {self._memory.summary}")

        # Format recent rounds as natural prose
        for round_mem in self._memory.rounds:
            round_text = self._format_round_memory(round_mem)
            if round_text:
                parts.append(round_text)

        if not parts:
            return ""

        header = "## Your Simulation Memories\n"
        return header + "\n".join(parts)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_identity_layer(self) -> str:
        """Assemble the identity section from persona fields."""
        p = self._persona
        traits_str = ", ".join(p.traits) if p.traits else "none specified"

        lines = [
            f"You are {p.name}, a {p.role}.",
            f"Background: {p.background}",
            f"Key traits: {traits_str}",
        ]

        if p.initial_opinion:
            lines.append(
                f"Your initial position was: \"{p.initial_opinion.position}\" "
                f"(confidence: {p.initial_opinion.confidence:.1f}). "
                f"Reasoning: {p.initial_opinion.reasoning}"
            )

        return "\n".join(lines)

    def _build_behavioral_instructions(self) -> str:
        """Return behavioral instructions for staying in character."""
        return (
            "## Instructions\n"
            "Stay in character at all times. Respond as this person would — "
            "referencing your background, traits, and simulation experiences naturally. "
            "Do not break character or acknowledge being an AI. "
            "Draw on your memories of the simulation when relevant to the conversation."
        )

    def _format_round_memory(self, round_mem: RoundMemory) -> str:
        """Format a single round's memory into natural prose."""
        parts: list[str] = []

        if round_mem.opinion:
            parts.append(
                f"In round {round_mem.round_number}, you held the position "
                f"\"{round_mem.opinion.position}\" "
                f"(confidence: {round_mem.opinion.confidence:.1f}). "
                f"Your reasoning: {round_mem.opinion.reasoning}"
            )

        if round_mem.interactions:
            interaction_str = "; ".join(round_mem.interactions)
            parts.append(
                f"During round {round_mem.round_number}, you interacted: {interaction_str}"
            )

        if round_mem.state_changes:
            changes = [f"{k} became {v}" for k, v in round_mem.state_changes.items()]
            parts.append(
                f"Notable changes in round {round_mem.round_number}: {', '.join(changes)}"
            )

        return " ".join(parts)

    def _history_tokens(self, history: list[dict[str, str]]) -> int:
        """Estimate total tokens across all messages in history."""
        total = 0
        for msg in history:
            total += estimate_tokens(msg["content"])
        return total
