"""AgentChat — orchestrates persona loading, memory retrieval, and LLM conversation."""

from __future__ import annotations

import json
from pathlib import Path

from mirrorfish.chat.character import CharacterMaintainer
from mirrorfish.memory.schemas import AgentMemory
from mirrorfish.memory.sliding_window import SlidingWindow
from mirrorfish.memory.store import MemoryStore
from mirrorfish.models import AgentPersona, AgentTask, WorkItem
from mirrorfish.providers.base import LLMProvider


class AgentChat:
    """Manages a chat session with a simulation agent.

    Loads the agent's persona from .daemon_personas.json, retrieves their
    simulation memory via MemoryStore + SlidingWindow, and uses an LLM
    provider to generate in-character responses via the synthetic WorkItem
    adapter pattern (MEM035).
    """

    def __init__(self, output_dir: str, agent_id: str, provider: LLMProvider) -> None:
        self._output_dir = output_dir
        self._agent_id = agent_id
        self._provider = provider
        self._maintainer: CharacterMaintainer | None = None
        self._persona: AgentPersona | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load persona from .daemon_personas.json and memory from MemoryStore.

        Must be called before send_message(). Raises FileNotFoundError if
        the personas file is missing, or KeyError if the agent_id is not found.
        """
        self._persona = self._load_persona()
        memory = self._load_memory()
        self._maintainer = CharacterMaintainer(
            persona=self._persona,
            memory=memory,
        )

    async def send_message(self, user_message: str) -> str:
        """Send a message to the agent and return their in-character response.

        Uses the synthetic WorkItem adapter pattern (MEM035): constructs a
        WorkItem with agent_id=self._agent_id, round_number=0, task_type='key',
        then builds an AgentTask with system_prompt + conversation as context,
        and calls provider.generate().

        Raises RuntimeError if load() has not been called.
        """
        if self._maintainer is None:
            raise RuntimeError("AgentChat.load() must be called before send_message()")

        # Add user message to build full context
        messages = self._maintainer.get_messages()

        # Build context string from conversation history + new user message
        context_parts: list[str] = []
        for msg in messages:
            if msg["role"] == "system":
                continue  # system prompt goes in system_prompt field
            context_parts.append(f"{msg['role'].capitalize()}: {msg['content']}")
        context_parts.append(f"User: {user_message}")
        context = "\n\n".join(context_parts)

        # Build system prompt
        system_prompt = self._maintainer.build_system_prompt()

        # Construct synthetic WorkItem (MEM035 adapter pattern)
        work_item = WorkItem(
            id=f"chat-{self._agent_id}",
            agent_id=self._agent_id,
            round_number=0,
            task_type="key",
            payload={"type": "chat", "user_message": user_message},
            priority=1,
        )

        # Build AgentTask
        task = AgentTask(
            work_item=work_item,
            context=context,
            system_prompt=system_prompt,
        )

        # Call LLM provider
        response = await self._provider.generate(task)

        # Record exchange in history
        self._maintainer.add_exchange(user_message, response.content)

        return response.content

    def get_conversation_history(self) -> list[dict[str, str]]:
        """Return the full conversation history for CLI display.

        Returns an empty list if load() has not been called yet.
        """
        if self._maintainer is None:
            return []
        # Return only user/assistant messages (not system prompt)
        return self._maintainer.get_messages()[1:]  # skip system msg

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_persona(self) -> AgentPersona:
        """Load agent persona from .daemon_personas.json in output_dir."""
        personas_path = Path(self._output_dir) / ".daemon_personas.json"
        if not personas_path.exists():
            raise FileNotFoundError(
                f"Personas file not found: {personas_path}. "
                "Has a simulation been run in this output directory?"
            )

        data = json.loads(personas_path.read_text(encoding="utf-8"))
        if self._agent_id not in data:
            available = list(data.keys())[:10]
            raise KeyError(
                f"Agent '{self._agent_id}' not found in personas. "
                f"Available agents: {available}"
            )

        return AgentPersona.model_validate(data[self._agent_id])

    def _load_memory(self) -> AgentMemory:
        """Load agent memory via MemoryStore + SlidingWindow."""
        store = MemoryStore(self._output_dir)
        all_rounds = store.read_all_rounds(self._agent_id)
        summary = store.read_summary(self._agent_id)

        window = SlidingWindow(window_size=5, token_budget=4000)
        return window.get_window(all_rounds, summary)
