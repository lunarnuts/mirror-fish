"""Unit tests for mirrorfish.engine.stance — StanceExtractor."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from mirrorfish.engine.stance import StanceExtractor
from mirrorfish.models import AgentTask, Opinion, WorkItem
from mirrorfish.prompts import load_prompt
from mirrorfish.providers.base import LLMProvider, LLMResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_opinion(position: str) -> Opinion:
    return Opinion(position=position, confidence=0.7, reasoning="test reasoning")


def _make_opinions() -> dict[str, Opinion]:
    return {
        "alice": _make_opinion("AI will definitely replace junior developers"),
        "bob": _make_opinion("AI is overhyped and won't change much"),
        "carol": _make_opinion("AI will augment developers but not replace them"),
    }


def _make_response(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="test-model",
        input_tokens=100,
        output_tokens=50,
        latency_ms=200.0,
    )


def _mock_provider(response_content: str) -> LLMProvider:
    provider = AsyncMock(spec=LLMProvider)
    provider.generate.return_value = _make_response(response_content)
    return provider


# ---------------------------------------------------------------------------
# Prompt construction tests
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    """Verify that the prompt sent to the LLM is well-formed."""

    @pytest.mark.asyncio
    async def test_prompt_lists_all_agents(self):
        """Context prompt includes every agent_id and their position."""
        opinions = _make_opinions()
        provider = _mock_provider(
            "alice: AI will displace junior developers soon\n"
            "bob: AI is overhyped and changes little\n"
            "carol: AI augments but does not replace devs\n"
        )
        extractor = StanceExtractor(provider)
        await extractor.extract(opinions, round_number=2)

        # Verify provider.generate was called with the right task
        call_args = provider.generate.call_args[0]
        task: AgentTask = call_args[0]

        assert task.system_prompt == load_prompt("stance", "system")
        assert "alice:" in task.context
        assert "bob:" in task.context
        assert "carol:" in task.context
        assert "AI will definitely replace junior developers" in task.context

    @pytest.mark.asyncio
    async def test_work_item_follows_pipeline_pattern(self):
        """WorkItem uses agent_id='stance_extractor' and correct round_number."""
        opinions = _make_opinions()
        provider = _mock_provider(
            "alice: AI will displace junior developers soon\n"
            "bob: AI is overhyped and changes little\n"
            "carol: AI augments but does not replace devs\n"
        )
        extractor = StanceExtractor(provider)
        await extractor.extract(opinions, round_number=5)

        task: AgentTask = provider.generate.call_args[0][0]
        work_item: WorkItem = task.work_item

        assert work_item.agent_id == "stance_extractor"
        assert work_item.round_number == 5
        assert work_item.task_type == "key"
        assert "stance-extract-r5" == work_item.id


# ---------------------------------------------------------------------------
# Successful parsing tests
# ---------------------------------------------------------------------------


class TestSuccessfulParsing:
    """Verify correct extraction from well-formed LLM responses."""

    @pytest.mark.asyncio
    async def test_basic_extraction(self):
        """Standard 3-agent extraction returns all labels."""
        opinions = _make_opinions()
        provider = _mock_provider(
            "alice: AI will displace junior developers soon\n"
            "bob: AI is overhyped and changes little\n"
            "carol: AI augments but does not replace devs\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {
            "alice": "AI will displace junior developers soon",
            "bob": "AI is overhyped and changes little",
            "carol": "AI augments but does not replace devs",
        }

    @pytest.mark.asyncio
    async def test_strips_quotes_from_labels(self):
        """Labels wrapped in quotes are cleaned."""
        opinions = {"alice": _make_opinion("test position")}
        provider = _mock_provider('alice: "AI will displace junior devs soon"')
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {"alice": "AI will displace junior devs soon"}

    @pytest.mark.asyncio
    async def test_handles_extra_whitespace(self):
        """Leading/trailing whitespace around IDs and labels is trimmed."""
        opinions = {"alice": _make_opinion("test")}
        provider = _mock_provider("  alice  :  AI will displace junior devs soon  \n")
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {"alice": "AI will displace junior devs soon"}


# ---------------------------------------------------------------------------
# Partial parse / lenient handling tests
# ---------------------------------------------------------------------------


class TestPartialParse:
    """Verify that partially unparseable responses still yield valid labels."""

    @pytest.mark.asyncio
    async def test_skips_lines_without_colon(self):
        """Lines lacking a colon separator are silently skipped."""
        opinions = _make_opinions()
        provider = _mock_provider(
            "alice: AI will displace junior developers soon\n"
            "Here is some extra commentary\n"
            "bob: AI is overhyped and changes little\n"
            "\n"
            "carol: AI augments but does not replace devs\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert len(result) == 3
        assert "alice" in result
        assert "bob" in result
        assert "carol" in result

    @pytest.mark.asyncio
    async def test_skips_unknown_agent_ids(self):
        """Lines with agent IDs not in our opinion set are skipped."""
        opinions = {"alice": _make_opinion("test")}
        provider = _mock_provider(
            "alice: AI will displace junior developers soon\n"
            "unknown_agent: This should be skipped entirely\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {"alice": "AI will displace junior developers soon"}
        assert "unknown_agent" not in result

    @pytest.mark.asyncio
    async def test_skips_labels_too_short(self):
        """Labels with fewer than 5 words are rejected."""
        opinions = _make_opinions()
        provider = _mock_provider(
            "alice: Too short label\n"
            "bob: AI is overhyped and changes little\n"
            "carol: AI augments but does not replace devs\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert "alice" not in result
        assert "bob" in result
        assert "carol" in result

    @pytest.mark.asyncio
    async def test_skips_labels_too_long(self):
        """Labels with more than 10 words are rejected."""
        opinions = {"alice": _make_opinion("test")}
        provider = _mock_provider(
            "alice: This is a label that has way too many words in it for our purposes\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert "alice" not in result

    @pytest.mark.asyncio
    async def test_partial_success_returns_valid_entries(self):
        """Some labels parse, others fail — returns only the valid ones."""
        opinions = _make_opinions()
        provider = _mock_provider(
            "alice: AI will displace junior developers soon\n"
            "bob: nope\n"  # too short (1 word)
            "carol: this is a way too long stance label that exceeds the ten word limit badly\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {"alice": "AI will displace junior developers soon"}


# ---------------------------------------------------------------------------
# Complete failure tests
# ---------------------------------------------------------------------------


class TestFailureHandling:
    """Verify graceful degradation when extraction fails entirely."""

    @pytest.mark.asyncio
    async def test_provider_exception_returns_empty_dict(self):
        """If provider.generate() raises, return {} and log warning."""
        opinions = _make_opinions()
        provider = AsyncMock(spec=LLMProvider)
        provider.generate.side_effect = RuntimeError("LLM unreachable")

        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=3)

        assert result == {}

    @pytest.mark.asyncio
    async def test_completely_unparseable_response_returns_empty(self):
        """If no lines parse at all, return {} and log warning."""
        opinions = _make_opinions()
        provider = _mock_provider("Sorry, I can't help with that request.")

        extractor = StanceExtractor(provider)
        with patch("mirrorfish.engine.stance.logger") as mock_logger:
            result = await extractor.extract(opinions, round_number=1)

        assert result == {}
        # Should log warning about no valid labels
        mock_logger.warning.assert_called()

    @pytest.mark.asyncio
    async def test_empty_response_content(self):
        """Empty string response returns empty dict."""
        opinions = _make_opinions()
        provider = _mock_provider("")

        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {}


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_empty_opinions_returns_empty_dict(self):
        """Calling extract with no opinions returns {} immediately."""
        provider = AsyncMock(spec=LLMProvider)
        extractor = StanceExtractor(provider)

        result = await extractor.extract({}, round_number=1)

        assert result == {}
        # Should NOT call the provider at all
        provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_label_exactly_five_words(self):
        """Label with exactly 5 words passes validation."""
        opinions = {"alice": _make_opinion("test")}
        provider = _mock_provider("alice: AI will replace junior devs\n")
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {"alice": "AI will replace junior devs"}

    @pytest.mark.asyncio
    async def test_label_exactly_ten_words(self):
        """Label with exactly 10 words passes validation."""
        opinions = {"alice": _make_opinion("test")}
        provider = _mock_provider(
            "alice: AI will definitely replace junior developers within the next decade\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {
            "alice": "AI will definitely replace junior developers within the next decade"
        }

    @pytest.mark.asyncio
    async def test_colon_in_label_text(self):
        """If label itself contains a colon, only first colon is split."""
        opinions = {"alice": _make_opinion("test")}
        provider = _mock_provider(
            "alice: AI future: displacement of junior developers\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=1)

        assert result == {"alice": "AI future: displacement of junior developers"}

    @pytest.mark.asyncio
    async def test_single_opinion_extraction(self):
        """Works correctly with a single agent."""
        opinions = {"solo": _make_opinion("AI is the future of everything")}
        provider = _mock_provider(
            "solo: AI will transform all knowledge work\n"
        )
        extractor = StanceExtractor(provider)
        result = await extractor.extract(opinions, round_number=0)

        assert result == {"solo": "AI will transform all knowledge work"}
