"""SeedAgent — extracts structured scenario data from a user prompt via LLM."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from mirrorfish.models import AgentTask, WorkItem
from mirrorfish.pipeline.seed_schema import SeedDocument
from mirrorfish.providers.base import ProviderError

if TYPE_CHECKING:
    from mirrorfish.config import SimulationConfig
    from mirrorfish.providers.base import LLMProvider

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt for seed extraction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a scenario extraction agent. Given a user prompt describing a topic for \
opinion simulation, extract structured data as a JSON object conforming exactly to \
this schema:

{
  "title": "<short title for the scenario>",
  "topic": "<one-sentence topic statement>",
  "context": "<paragraph describing the scenario context>",
  "parameters": {
    "location": "<geographic scope>",
    "domain": "<policy domain or subject area>",
    "time_horizon": "<timeframe under consideration>",
    "population_scale": "<one of: local, regional, national, global>"
  },
  "entities": [
    {"name": "...", "type": "...", "description": "...", "relevance": "..."}
  ],
  "relationships": [
    {"source": "...", "target": "...", "type": "...", "description": "..."}
  ],
  "stakes": [
    {"description": "...", "affected_entities": ["..."], "magnitude": "<low|medium|high|critical>"}
  ],
  "key_questions": ["..."]
}

Rules:
- Return ONLY the JSON object, no markdown fences, no explanation.
- Entities should include organizations, people, concepts, and policies relevant to the topic.
- Relationships should capture key dynamics between entities.
- Stakes should identify what is at risk and for whom.
- key_questions should list 3-5 open questions the simulation should explore.
- population_scale must be one of: local, regional, national, global.
- magnitude must be one of: low, medium, high, critical.
"""

_RETRY_PROMPT = """\
Your previous response was not valid JSON. The parse error was:

{error}

Please return ONLY a valid JSON object conforming to the schema. No markdown fences, \
no explanation text — just the raw JSON object.
"""


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SeedParseError(Exception):
    """Raised when the LLM response cannot be parsed into a SeedDocument."""

    def __init__(self, message: str, *, raw_content: str) -> None:
        super().__init__(message)
        self.raw_content = raw_content


# ---------------------------------------------------------------------------
# SeedAgent
# ---------------------------------------------------------------------------


class SeedAgent:
    """Generates a SeedDocument from a user prompt via the LLM provider.

    Uses the existing LLMProvider abstraction by constructing a synthetic
    WorkItem and AgentTask to call provider.generate().
    """

    def __init__(self, provider: LLMProvider, config: SimulationConfig) -> None:
        self._provider = provider
        self._config = config

    async def generate_from_prompt(self, prompt: str) -> SeedDocument:
        """Extract structured scenario data from a text prompt.

        Makes up to two LLM calls — one initial extraction and one retry
        if the first response fails JSON parsing.

        Raises:
            SeedParseError: If the response cannot be parsed after retry.
            ProviderError: If the underlying provider fails.
        """
        logger.info("Seed generation started for prompt (%.80s...)", prompt[:80])

        work_item = WorkItem(
            id="seed-gen",
            agent_id="seed_agent",
            round_number=0,
            task_type="key",
            payload={"prompt": prompt},
        )

        task = AgentTask(
            work_item=work_item,
            context=prompt,
            system_prompt=_SYSTEM_PROMPT,
        )

        response = await self._provider.generate(task)

        # Attempt to parse the initial response
        seed_doc = self._try_parse(response.content, prompt)
        if seed_doc is not None:
            self._write_seed_md(seed_doc)
            logger.info("Seed generation complete — title=%r", seed_doc.title)
            return seed_doc

        # Retry once with error context
        logger.warning("First parse attempt failed, retrying with error guidance")
        parse_error = self._get_parse_error(response.content)

        retry_context = (
            f"{prompt}\n\n---\n\n"
            f"{_RETRY_PROMPT.format(error=parse_error)}\n\n"
            f"Original response that failed:\n{response.content[:500]}"
        )

        retry_task = AgentTask(
            work_item=work_item,
            context=retry_context,
            system_prompt=_SYSTEM_PROMPT,
        )

        retry_response = await self._provider.generate(retry_task)
        seed_doc = self._try_parse(retry_response.content, prompt)

        if seed_doc is not None:
            self._write_seed_md(seed_doc)
            logger.info("Seed generation complete (after retry) — title=%r", seed_doc.title)
            return seed_doc

        # Both attempts failed
        snippet = retry_response.content[:200]
        logger.error("Seed parse failure after retry. Response snippet: %s", snippet)
        raise SeedParseError(
            f"Failed to parse LLM response as SeedDocument after retry: {snippet}",
            raw_content=retry_response.content,
        )

    async def generate_from_file(self, path: Path) -> SeedDocument:
        """Read a prompt from a file and generate a SeedDocument.

        Args:
            path: Path to a text file containing the user prompt.

        Returns:
            The generated SeedDocument.
        """
        content = path.read_text(encoding="utf-8")
        return await self.generate_from_prompt(content)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _try_parse(self, content: str, raw_prompt: str) -> SeedDocument | None:
        """Attempt to parse LLM content as JSON into a SeedDocument."""
        try:
            # Strip markdown code fences if present
            cleaned = content.strip()
            if cleaned.startswith("```"):
                # Remove opening fence line
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                # Remove closing fence
                if cleaned.endswith("```"):
                    cleaned = cleaned[: -3].rstrip()

            data = json.loads(cleaned)
            data["raw_prompt"] = raw_prompt
            return SeedDocument.model_validate(data)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.debug("Parse attempt failed: %s", exc)
            return None

    def _get_parse_error(self, content: str) -> str:
        """Get a descriptive parse error for retry prompting."""
        try:
            cleaned = content.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[: -3].rstrip()
            json.loads(cleaned)
            return "Valid JSON but does not match the required schema."
        except json.JSONDecodeError as exc:
            return f"JSON parse error: {exc}"

    def _write_seed_md(self, doc: SeedDocument) -> None:
        """Write the seed document as markdown to config.output_dir/seed.md."""
        output_dir = Path(self._config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        seed_path = output_dir / "seed.md"
        seed_path.write_text(doc.to_markdown(), encoding="utf-8")
        logger.debug("Wrote seed.md to %s", seed_path)
