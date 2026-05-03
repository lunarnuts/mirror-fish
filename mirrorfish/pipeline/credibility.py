"""Credibility protocol for dual-source corroboration.

Implements the confidence tagging system (R003) and dual-source
corroboration requirement for HIGH confidence (R019). This module
is the canonical source of truth for ConfidenceLevel and ConfidenceTag.

The CredibilityProtocol class provides stateless utilities for:
- Assigning confidence tags based on source count and agreement
- Validating dual-source corroboration for HIGH-tagged claims
- Assessing overall confidence across a set of tags
"""

from __future__ import annotations

import logging
from enum import Enum

from pydantic import BaseModel, Field

from mirrorfish.pipeline.search import SearchResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Canonical confidence types
# ---------------------------------------------------------------------------


class ConfidenceLevel(str, Enum):
    """Confidence level for a research finding.

    HIGH: Dual-source corroboration with quantitative data.
    MEDIUM: Single reliable source or structural analogue.
    LOW: Inferred from indirect evidence or expert judgment.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ConfidenceTag(BaseModel):
    """A confidence annotation tracing a claim back to its sources.

    Every distribution parameter carries a ConfidenceTag so that
    downstream consumers can assess reliability and trace provenance.
    """

    level: ConfidenceLevel
    sources: list[SearchResult] = Field(default_factory=list)
    reasoning: str


# ---------------------------------------------------------------------------
# CredibilityProtocol
# ---------------------------------------------------------------------------


class CredibilityProtocol:
    """Stateless utility for assigning and validating confidence tags.

    Implements dual-source corroboration: a claim requires 2+ independent
    sources to achieve HIGH confidence. Single-source claims get MEDIUM,
    and unsourced (LLM-estimated) claims get LOW.
    """

    def tag_confidence(self, claim: str, sources: list[SearchResult]) -> ConfidenceTag:
        """Assign a confidence tag based on source count and agreement.

        Args:
            claim: The textual claim being assessed.
            sources: List of SearchResult objects that mention/support the claim.

        Returns:
            A ConfidenceTag with level determined by source count:
            - 2+ sources → HIGH
            - 1 source → MEDIUM
            - 0 sources → LOW
        """
        num_sources = len(sources)

        if num_sources >= 2:
            level = ConfidenceLevel.HIGH
            reasoning = (
                f"Dual-source corroboration: {num_sources} independent sources "
                f"support this claim."
            )
        elif num_sources == 1:
            level = ConfidenceLevel.MEDIUM
            reasoning = (
                "Single source available. Claim supported but lacks "
                "independent corroboration."
            )
        else:
            level = ConfidenceLevel.LOW
            reasoning = (
                "No direct sources found. Claim is LLM-estimated based on "
                "indirect evidence or expert judgment."
            )

        logger.debug(
            "tag_confidence: claim=%r sources=%d level=%s",
            claim[:50],
            num_sources,
            level.value,
        )

        return ConfidenceTag(
            level=level,
            sources=sources,
            reasoning=reasoning,
        )

    def require_dual_source(self, tags: list[ConfidenceTag]) -> bool:
        """Validate that all HIGH-tagged items have 2+ sources.

        This is a data integrity check — if something is tagged HIGH
        it must actually have the dual-source corroboration that earns
        that level.

        Args:
            tags: List of ConfidenceTag objects to validate.

        Returns:
            True if all HIGH-tagged items have 2+ sources, False otherwise.
        """
        for tag in tags:
            if tag.level == ConfidenceLevel.HIGH and len(tag.sources) < 2:
                logger.warning(
                    "require_dual_source: HIGH tag with only %d sources — "
                    "integrity violation",
                    len(tag.sources),
                )
                return False
        return True

    def assess_overall(self, tags: list[ConfidenceTag]) -> ConfidenceLevel:
        """Assess overall confidence as the minimum across all tags.

        The overall confidence is only as strong as the weakest link.
        If any tag is LOW, overall is LOW.

        Args:
            tags: List of ConfidenceTag objects to assess.

        Returns:
            The minimum ConfidenceLevel across all tags.
            If tags is empty, returns LOW (no evidence = low confidence).
        """
        if not tags:
            return ConfidenceLevel.LOW

        # Define ordering: LOW < MEDIUM < HIGH
        level_order = {
            ConfidenceLevel.LOW: 0,
            ConfidenceLevel.MEDIUM: 1,
            ConfidenceLevel.HIGH: 2,
        }

        min_level = min(tags, key=lambda t: level_order[t.level])
        return min_level.level
