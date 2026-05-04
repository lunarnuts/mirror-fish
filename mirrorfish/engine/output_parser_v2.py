"""V2 structured output parser — extracts AgentOutput from LLM responses.

Parses section-header delimited responses using the v2 format:
BELIEF, PUBLIC, PRIVATE, CONFIDENCE, REASONING, ACTION.

Supports key-agent (full format) and crowd batch (simplified) responses.
"""

from __future__ import annotations

import re

from mirrorfish.models_v2 import AgentAction, AgentOutput, PrivateMessage


# ---------------------------------------------------------------------------
# Section extraction helpers
# ---------------------------------------------------------------------------

_SECTION_PATTERN = re.compile(
    r"^([A-Z_]+):\s*(.+?)(?=^[A-Z_]+:|\Z)",
    re.MULTILINE | re.DOTALL,
)

_AGENT_DELIMITER = re.compile(r"^AGENT:(\S+)", re.MULTILINE)

_PRIVATE_LINE = re.compile(r"^@(\S+):\s*(.+)$", re.MULTILINE)

_ACTION_PATTERN = re.compile(
    r"^(POST|AMPLIFY|COUNTER|COALITION|REFRAME|SILENT)"
    r"(?:\s+\[target:(\S+?)\])?"
    r"(?:\s+\[reframe:(.+?)\])?",
    re.IGNORECASE,
)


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

    Handles: 0.8, 80%, 80 (all → 0.8). Values clamped to [0.0, 1.0].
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


def _parse_private(raw: str) -> list[PrivateMessage]:
    """Parse PRIVATE section into list of PrivateMessage objects.

    Format: @<agent_id>: <message> (one per line).
    """
    messages: list[PrivateMessage] = []
    for match in _PRIVATE_LINE.finditer(raw):
        messages.append(
            PrivateMessage(recipient_id=match.group(1), content=match.group(2).strip())
        )
    return messages


def _parse_action(raw: str) -> AgentAction:
    """Parse ACTION section into AgentAction.

    Format: <TYPE> [target:<agent_id>] [reframe:<text>]
    Fallback: unknown/malformed → POST with no target.
    """
    match = _ACTION_PATTERN.match(raw.strip())
    if not match:
        return AgentAction(type="POST")

    action_type = match.group(1).upper()
    # Validate action type against known types
    valid_types = {"POST", "AMPLIFY", "COUNTER", "COALITION", "REFRAME", "SILENT"}
    if action_type not in valid_types:
        return AgentAction(type="POST")

    target = match.group(2) or None
    reframe = match.group(3) or None

    return AgentAction(type=action_type, target_agent_id=target, reframe_text=reframe)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_key_agent_output(text: str) -> AgentOutput:
    """Parse a key-agent LLM response into AgentOutput.

    Expected sections: BELIEF, PUBLIC, PRIVATE, CONFIDENCE, REASONING, ACTION.

    Fallback rules:
    - missing BELIEF → use PUBLIC
    - missing PUBLIC → use BELIEF
    - missing ACTION → POST
    - missing CONFIDENCE → 0.5
    - missing PRIVATE → empty list
    - malformed ACTION → POST with no target

    Args:
        text: Raw LLM response text.

    Returns:
        AgentOutput with extracted or default values.
    """
    sections = _extract_sections(text)

    # Extract with fallback rules
    belief = sections.get("BELIEF", "").strip()
    public = sections.get("PUBLIC", "").strip()

    # Fallback: missing BELIEF → use PUBLIC; missing PUBLIC → use BELIEF
    if not belief:
        belief = public if public else "No position stated"
    if not public:
        public = belief

    confidence = _parse_confidence(sections.get("CONFIDENCE", "0.5"))
    reasoning = sections.get("REASONING", "").strip() or "No reasoning provided"

    # PRIVATE parsing
    private_raw = sections.get("PRIVATE", "")
    private_messages = _parse_private(private_raw)

    # ACTION parsing with fallback
    action_raw = sections.get("ACTION", "")
    if action_raw:
        action = _parse_action(action_raw)
    else:
        action = AgentAction(type="POST")

    return AgentOutput(
        belief=belief,
        public_statement=public,
        private_messages=private_messages,
        confidence=confidence,
        reasoning=reasoning,
        action=action,
    )


def parse_crowd_batch_output(text: str) -> dict[str, AgentOutput]:
    """Parse a batch (crowd) LLM response with multiple agent sections.

    Expects AGENT:{agent_id} delimiters separating per-agent blocks.
    Each block uses simplified format: BELIEF, PUBLIC, CONFIDENCE, ACTION
    (POST or SILENT only for crowd agents).

    Args:
        text: Raw LLM batch response text.

    Returns:
        Dict mapping agent_id → AgentOutput. Empty dict if no
        AGENT: delimiters are found.
    """
    splits = _AGENT_DELIMITER.split(text)

    # splits layout: [preamble, agent_id_1, content_1, agent_id_2, content_2, ...]
    if len(splits) < 3:
        return {}

    results: dict[str, AgentOutput] = {}
    for i in range(1, len(splits), 2):
        agent_id = splits[i].strip()
        content = splits[i + 1] if (i + 1) < len(splits) else ""
        sections = _extract_sections(content)

        belief = sections.get("BELIEF", "").strip()
        public = sections.get("PUBLIC", "").strip()

        if not belief:
            belief = public if public else "No position stated"
        if not public:
            public = belief

        confidence = _parse_confidence(sections.get("CONFIDENCE", "0.5"))
        reasoning = sections.get("REASONING", "").strip() or "No reasoning provided"

        # Crowd agents only use POST or SILENT
        action_raw = sections.get("ACTION", "").strip().upper()
        if action_raw == "SILENT":
            action = AgentAction(type="SILENT")
        else:
            action = AgentAction(type="POST")

        results[agent_id] = AgentOutput(
            belief=belief,
            public_statement=public,
            private_messages=[],
            confidence=confidence,
            reasoning=reasoning,
            action=action,
        )

    return results
