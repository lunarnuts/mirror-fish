"""Tests for the v2 output parser (key-agent and batch parsing)."""

from __future__ import annotations

import pytest

from mirrorfish.engine.output_parser_v2 import (
    parse_crowd_batch_output,
    parse_key_agent_output,
)
from mirrorfish.models_v2 import AgentAction, AgentOutput, PrivateMessage


# ---------------------------------------------------------------------------
# Happy path — all sections present
# ---------------------------------------------------------------------------


class TestKeyAgentHappyPath:
    """Full key-agent responses with all sections."""

    def test_all_sections_present(self):
        text = (
            "BELIEF: The market will recover in Q3\n"
            "PUBLIC: I think recovery is likely soon\n"
            "PRIVATE: @agent_b: Let's coordinate our messaging\n"
            "CONFIDENCE: 0.85\n"
            "REASONING: Historical patterns suggest V-shaped recovery\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert isinstance(result, AgentOutput)
        assert result.belief == "The market will recover in Q3"
        assert result.public_statement == "I think recovery is likely soon"
        assert result.confidence == 0.85
        assert result.reasoning == "Historical patterns suggest V-shaped recovery"
        assert result.action.type == "POST"
        assert len(result.private_messages) == 1
        assert result.private_messages[0].recipient_id == "agent_b"
        assert result.private_messages[0].content == "Let's coordinate our messaging"

    def test_multiline_sections(self):
        text = (
            "BELIEF: Complex belief that spans\n"
            "multiple lines of text\n"
            "PUBLIC: A public statement\n"
            "CONFIDENCE: 0.7\n"
            "REASONING: Because reasons\nthat also span lines\n"
            "ACTION: SILENT\n"
        )
        result = parse_key_agent_output(text)
        assert "Complex belief that spans\nmultiple lines of text" == result.belief
        assert result.action.type == "SILENT"


# ---------------------------------------------------------------------------
# Partial output — missing sections, fallback rules
# ---------------------------------------------------------------------------


class TestFallbackRules:
    """Each section missing individually → correct defaults applied."""

    def test_missing_belief_uses_public(self):
        text = (
            "PUBLIC: The public view\n"
            "CONFIDENCE: 0.6\n"
            "REASONING: Some reasoning\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert result.belief == "The public view"
        assert result.public_statement == "The public view"

    def test_missing_public_uses_belief(self):
        text = (
            "BELIEF: The inner belief\n"
            "CONFIDENCE: 0.6\n"
            "REASONING: Some reasoning\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert result.public_statement == "The inner belief"
        assert result.belief == "The inner belief"

    def test_missing_action_defaults_to_post(self):
        text = (
            "BELIEF: Something\n"
            "PUBLIC: Something public\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: Because\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == "POST"
        assert result.action.target_agent_id is None

    def test_missing_confidence_defaults_to_05(self):
        text = (
            "BELIEF: Something\n"
            "PUBLIC: Something public\n"
            "REASONING: Because\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert result.confidence == 0.5

    def test_missing_private_defaults_to_empty(self):
        text = (
            "BELIEF: Something\n"
            "PUBLIC: Something public\n"
            "CONFIDENCE: 0.7\n"
            "REASONING: Because\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert result.private_messages == []

    def test_missing_both_belief_and_public(self):
        text = (
            "CONFIDENCE: 0.5\n"
            "REASONING: No position at all\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert result.belief == "No position stated"
        assert result.public_statement == "No position stated"


# ---------------------------------------------------------------------------
# PRIVATE multi-line parsing
# ---------------------------------------------------------------------------


class TestPrivateParsing:
    """PRIVATE section with multiple recipients."""

    def test_two_recipients(self):
        text = (
            "BELIEF: My belief\n"
            "PUBLIC: My public\n"
            "PRIVATE: @alice: Secret to Alice\n"
            "@bob: Secret to Bob\n"
            "CONFIDENCE: 0.8\n"
            "REASONING: Good reasons\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert len(result.private_messages) == 2
        assert result.private_messages[0].recipient_id == "alice"
        assert result.private_messages[0].content == "Secret to Alice"
        assert result.private_messages[1].recipient_id == "bob"
        assert result.private_messages[1].content == "Secret to Bob"

    def test_three_recipients(self):
        text = (
            "BELIEF: My belief\n"
            "PUBLIC: My public\n"
            "PRIVATE: @a: msg1\n"
            "@b: msg2\n"
            "@c: msg3\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert len(result.private_messages) == 3
        ids = [m.recipient_id for m in result.private_messages]
        assert ids == ["a", "b", "c"]

    def test_single_char_agent_ids(self):
        text = (
            "BELIEF: X\n"
            "PUBLIC: Y\n"
            "PRIVATE: @x: hi\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert len(result.private_messages) == 1
        assert result.private_messages[0].recipient_id == "x"


# ---------------------------------------------------------------------------
# ACTION sub-parsing — all 6 types
# ---------------------------------------------------------------------------


class TestActionParsing:
    """ACTION section parsing for all types and modifiers."""

    @pytest.mark.parametrize(
        "action_type",
        ["POST", "AMPLIFY", "COUNTER", "COALITION", "REFRAME", "SILENT"],
    )
    def test_all_action_types(self, action_type: str):
        text = (
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            f"ACTION: {action_type}\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == action_type

    def test_action_with_target(self):
        text = (
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: AMPLIFY [target:agent_42]\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == "AMPLIFY"
        assert result.action.target_agent_id == "agent_42"

    def test_action_with_reframe(self):
        text = (
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: REFRAME [reframe:Let me put this differently]\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == "REFRAME"
        assert result.action.reframe_text == "Let me put this differently"

    def test_action_with_target_and_reframe(self):
        text = (
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: COUNTER [target:bob] [reframe:Actually no]\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == "COUNTER"
        assert result.action.target_agent_id == "bob"
        assert result.action.reframe_text == "Actually no"

    def test_malformed_action_defaults_to_post(self):
        text = (
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: GIBBERISH NONSENSE\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == "POST"
        assert result.action.target_agent_id is None

    def test_unknown_action_type_defaults_to_post(self):
        text = (
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: DANCE [target:nobody]\n"
        )
        result = parse_key_agent_output(text)
        assert result.action.type == "POST"


# ---------------------------------------------------------------------------
# Batch parsing
# ---------------------------------------------------------------------------


class TestBatchParsing:
    """Crowd batch output parsing with AGENT: delimiters."""

    def test_two_agents(self):
        text = (
            "AGENT:crowd_1\n"
            "BELIEF: I agree with the majority\n"
            "PUBLIC: Yes, likely\n"
            "CONFIDENCE: 0.6\n"
            "REASONING: Most people think so\n"
            "ACTION: POST\n"
            "AGENT:crowd_2\n"
            "BELIEF: I disagree\n"
            "PUBLIC: Unlikely in my view\n"
            "CONFIDENCE: 0.4\n"
            "REASONING: Contrarian reasoning\n"
            "ACTION: SILENT\n"
        )
        results = parse_crowd_batch_output(text)
        assert len(results) == 2
        assert "crowd_1" in results
        assert "crowd_2" in results
        assert results["crowd_1"].belief == "I agree with the majority"
        assert results["crowd_1"].action.type == "POST"
        assert results["crowd_2"].belief == "I disagree"
        assert results["crowd_2"].action.type == "SILENT"

    def test_three_agents(self):
        text = (
            "AGENT:a\n"
            "BELIEF: B1\n"
            "PUBLIC: P1\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R1\n"
            "ACTION: POST\n"
            "AGENT:b\n"
            "BELIEF: B2\n"
            "PUBLIC: P2\n"
            "CONFIDENCE: 0.7\n"
            "REASONING: R2\n"
            "ACTION: SILENT\n"
            "AGENT:c\n"
            "BELIEF: B3\n"
            "PUBLIC: P3\n"
            "CONFIDENCE: 0.3\n"
            "REASONING: R3\n"
            "ACTION: POST\n"
        )
        results = parse_crowd_batch_output(text)
        assert len(results) == 3
        assert results["b"].confidence == 0.7
        assert results["c"].action.type == "POST"

    def test_crowd_non_post_silent_defaults_to_post(self):
        """Crowd agents only get POST or SILENT; other types → POST."""
        text = (
            "AGENT:x\n"
            "BELIEF: B\n"
            "PUBLIC: P\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: AMPLIFY\n"
        )
        results = parse_crowd_batch_output(text)
        assert results["x"].action.type == "POST"

    def test_no_delimiters_returns_empty(self):
        text = "Just some random text with no AGENT: markers"
        results = parse_crowd_batch_output(text)
        assert results == {}

    def test_preamble_ignored(self):
        text = (
            "Some preamble text here\n"
            "AGENT:first\n"
            "BELIEF: First belief\n"
            "PUBLIC: First public\n"
            "CONFIDENCE: 0.5\n"
            "REASONING: R\n"
            "ACTION: POST\n"
        )
        results = parse_crowd_batch_output(text)
        assert len(results) == 1
        assert "first" in results


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Empty input, whitespace only, single section only."""

    def test_empty_string(self):
        result = parse_key_agent_output("")
        assert isinstance(result, AgentOutput)
        assert result.belief == "No position stated"
        assert result.public_statement == "No position stated"
        assert result.confidence == 0.5
        assert result.action.type == "POST"
        assert result.private_messages == []

    def test_whitespace_only(self):
        result = parse_key_agent_output("   \n\n  \t  \n")
        assert isinstance(result, AgentOutput)
        assert result.belief == "No position stated"
        assert result.confidence == 0.5

    def test_single_section_only_belief(self):
        result = parse_key_agent_output("BELIEF: Just a belief\n")
        assert result.belief == "Just a belief"
        assert result.public_statement == "Just a belief"  # fallback
        assert result.confidence == 0.5
        assert result.action.type == "POST"

    def test_single_section_only_public(self):
        result = parse_key_agent_output("PUBLIC: Just public\n")
        assert result.belief == "Just public"  # fallback
        assert result.public_statement == "Just public"

    def test_garbage_text(self):
        """Garbage text → AgentOutput with defaults, position from garbage."""
        result = parse_key_agent_output("Hello world this is not structured at all!")
        assert isinstance(result, AgentOutput)
        assert result.belief == "No position stated"
        assert result.confidence == 0.5
        assert result.action.type == "POST"

    def test_very_long_content(self):
        long_text = "x" * 10000
        text = f"BELIEF: {long_text}\nPUBLIC: short\nCONFIDENCE: 0.9\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.belief == long_text
        assert result.confidence == 0.9


# ---------------------------------------------------------------------------
# Confidence edge cases
# ---------------------------------------------------------------------------


class TestConfidenceEdgeCases:
    """Different confidence formats."""

    def test_percentage_format(self):
        text = "BELIEF: B\nPUBLIC: P\nCONFIDENCE: 80%\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.confidence == 0.8

    def test_decimal_format(self):
        text = "BELIEF: B\nPUBLIC: P\nCONFIDENCE: 0.8\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.confidence == 0.8

    def test_bare_number_format(self):
        text = "BELIEF: B\nPUBLIC: P\nCONFIDENCE: 80\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.confidence == 0.8

    def test_non_numeric_defaults_to_05(self):
        text = "BELIEF: B\nPUBLIC: P\nCONFIDENCE: very high\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.confidence == 0.5

    def test_over_100_clamped(self):
        text = "BELIEF: B\nPUBLIC: P\nCONFIDENCE: 150%\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.confidence == 1.0

    def test_zero_confidence(self):
        text = "BELIEF: B\nPUBLIC: P\nCONFIDENCE: 0\nREASONING: R\nACTION: POST\n"
        result = parse_key_agent_output(text)
        assert result.confidence == 0.0


# ---------------------------------------------------------------------------
# Negative tests from plan
# ---------------------------------------------------------------------------


class TestNegativeCases:
    """Malformed inputs, error paths, boundary conditions."""

    def test_empty_string_returns_defaults(self):
        result = parse_key_agent_output("")
        assert result.belief == "No position stated"
        assert result.public_statement == "No position stated"
        assert result.confidence == 0.5
        assert result.action.type == "POST"
        assert result.private_messages == []
        assert result.reasoning == "No reasoning provided"

    def test_newlines_within_sections(self):
        text = (
            "BELIEF: Line one\nLine two\nLine three\n"
            "PUBLIC: Also multi\nline public\n"
            "CONFIDENCE: 0.7\n"
            "REASONING: Multi\nline\nreasoning\n"
            "ACTION: POST\n"
        )
        result = parse_key_agent_output(text)
        assert "Line one\nLine two\nLine three" == result.belief
        assert "Also multi\nline public" == result.public_statement
        assert "Multi\nline\nreasoning" == result.reasoning

    def test_batch_empty_returns_empty_dict(self):
        assert parse_crowd_batch_output("") == {}

    def test_batch_whitespace_returns_empty_dict(self):
        assert parse_crowd_batch_output("   \n\n  ") == {}
