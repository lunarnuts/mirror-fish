"""Structured output parser — extracts Opinion and metadata from LLM responses.

Parses section-header delimited responses (more robust than JSON with LLMs).
Supports single-agent responses and batch (crowd) responses with multiple
agent sections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from mirrorfish.models import Opinion


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ParsedResponse:
    """Parsed structured output from an LLM agent response.

    Attributes:
        opinion: The agent's opinion (position, confidence, reasoning).
        influences: List of agent IDs that influenced this response.
        speech: The agent's public-facing statement for the round.
    """

    opinion: Opinion
    influences: list[str] = field(default_factory=list)
    speech: str = ""


# ---------------------------------------------------------------------------
# Section extraction helpers
# ---------------------------------------------------------------------------

_SECTION_PATTERN = re.compile(
    r"^([A-Z_]+):\s*(.+?)(?=^[A-Z_]+:|\Z)",
    re.MULTILINE | re.DOTALL,
)

_AGENT_DELIMITER = re.compile(r"^AGENT:(\S+)", re.MULTILINE)


def _extract_sections(text: str) -> dict[str, str]:
    """Extract section header → content mapping from response text."""
    sections: dict[str, str] = {}
    for match in _SECTION_PATTERN.finditer(text):
        key = match.group(1).strip()
        value = match.group(2).strip()
        sections[key] = value
    return sections


def _parse_confidence(raw: str) -> float:
    """Parse confidence value, falling back to 0.5.

    Handles: 0.8, 80%, 80 (all → 0.8). Values like 1.5 are
    treated as out-of-range decimals and clamped to 1.0.
    Percentage normalization only applies to explicit '%' suffix
    or values >= 10 (clearly not on a 0-1 scale).
    """
    try:
        stripped = raw.strip()
        is_percentage = stripped.endswith("%")
        value = float(stripped.rstrip("%"))
        # Normalize: explicit % or clearly a percentage (>=10)
        if is_percentage or value >= 10.0:
            value = value / 100.0
        return max(0.0, min(1.0, value))
    except (ValueError, TypeError):
        return 0.5


def _parse_influences(raw: str) -> list[str]:
    """Parse influences list from comma/newline-separated string."""
    if not raw:
        return []
    # Handle comma-separated, newline-separated, or mixed
    items = re.split(r"[,\n]+", raw)
    return [item.strip().strip("-•* ") for item in items if item.strip().strip("-•* ")]


def _build_parsed_response(sections: dict[str, str]) -> ParsedResponse:
    """Build a ParsedResponse from extracted sections with graceful defaults."""
    position = sections.get("OPINION", "").strip()
    confidence = _parse_confidence(sections.get("CONFIDENCE", "0.5"))
    reasoning = sections.get("REASONING", "").strip()
    influences = _parse_influences(sections.get("INFLUENCES", ""))
    speech = sections.get("SPEECH", "").strip()

    opinion = Opinion(
        position=position or "No position stated",
        confidence=confidence,
        reasoning=reasoning or "No reasoning provided",
    )

    return ParsedResponse(opinion=opinion, influences=influences, speech=speech)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_agent_response(text: str) -> ParsedResponse:
    """Parse a single-agent LLM response into structured fields.

    Looks for section headers: OPINION:, CONFIDENCE:, REASONING:,
    INFLUENCES:, SPEECH:. Missing sections use defaults.

    Args:
        text: Raw LLM response text.

    Returns:
        ParsedResponse with extracted or default values.
    """
    sections = _extract_sections(text)
    return _build_parsed_response(sections)


def parse_batch_response(text: str) -> dict[str, ParsedResponse]:
    """Parse a batch (crowd) LLM response with multiple agent sections.

    Expects AGENT:{agent_id} delimiters separating per-agent blocks.
    Each block is parsed independently via parse_agent_response.

    Args:
        text: Raw LLM batch response text.

    Returns:
        Dict mapping agent_id → ParsedResponse. Empty dict if no
        AGENT: delimiters are found.
    """
    # Split by AGENT:{id} delimiter
    splits = _AGENT_DELIMITER.split(text)

    # splits layout: [preamble, agent_id_1, content_1, agent_id_2, content_2, ...]
    if len(splits) < 3:
        # No valid AGENT: delimiters found — try parsing as single response
        return {}

    results: dict[str, ParsedResponse] = {}
    # Skip preamble (index 0), then pairs of (agent_id, content)
    for i in range(1, len(splits), 2):
        agent_id = splits[i].strip()
        content = splits[i + 1] if (i + 1) < len(splits) else ""
        results[agent_id] = parse_agent_response(content)

    return results
