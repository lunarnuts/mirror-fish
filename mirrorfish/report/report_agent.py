"""ReportAgent — pure data-analysis module that produces a PredictionReport.

No LLM dependency. Consumes simulation artifacts (round_states, personas,
config, stop_reason) and generates structured + markdown reports.
"""

from __future__ import annotations

from datetime import datetime, timezone

from mirrorfish.config import SimulationConfig
from mirrorfish.engine.convergence import ConvergenceDetector, normalize_position
from mirrorfish.models import AgentPersona, RoundState
from mirrorfish.report.schemas import (
    CausalChain,
    DivergencePoint,
    PredictionReport,
)


class ReportAgent:
    """Aggregates simulation outputs into a structured PredictionReport.

    Pure data analysis — no LLM calls, no side effects beyond building
    the report dataclass and rendering markdown.
    """

    def __init__(
        self,
        round_states: list[RoundState],
        personas: dict[str, AgentPersona],
        config: SimulationConfig,
        stop_reason: str | None,
    ) -> None:
        self.round_states = round_states
        self.personas = personas
        self.config = config
        self.stop_reason = stop_reason or "unknown"
        self._detector = ConvergenceDetector(
            threshold=config.convergence_threshold,
            stability_rounds=config.convergence_rounds,
        )

    # ------------------------------------------------------------------
    # Internal analysis methods
    # ------------------------------------------------------------------

    def _compute_confidence_interval(self) -> tuple[float, float, float]:
        """Derive (low, mid, high) confidence from opinion clustering.

        Mid = largest cluster fraction (what percentage of agents agree).
        spread_factor = diversity of positions (1 - largest_cluster / total).
        Low = mid * (1 - spread_factor).
        High = min(1.0, mid * (1 + spread_factor * 0.5)).
        """
        if not self.round_states:
            return (0.0, 0.0, 0.0)

        final_state = self.round_states[-1]

        if not final_state.opinions:
            return (0.0, 0.0, 0.0)

        distribution = self._detector.get_opinion_distribution(final_state.opinions)
        total = sum(distribution.values())

        if total == 0:
            return (0.0, 0.0, 0.0)

        largest_cluster = max(distribution.values())
        # Mid confidence = what fraction of agents agree on the top position
        mid = largest_cluster / total

        # If convergence_score was computed, prefer it
        if final_state.convergence_score is not None and final_state.convergence_score > 0:
            mid = final_state.convergence_score

        spread_factor = 1.0 - (largest_cluster / total)
        low = mid * (1.0 - spread_factor)
        high = min(1.0, mid * (1.0 + spread_factor * 0.5))
        return (low, mid, high)

    def _extract_prediction_summary(self) -> str:
        """Find the majority position from final round opinions."""
        if not self.round_states:
            return ""

        final_state = self.round_states[-1]
        if not final_state.opinions:
            return ""

        distribution = self._detector.get_opinion_distribution(final_state.opinions)
        if not distribution:
            return ""

        # Majority position is the one with the most agents
        majority_position = max(distribution, key=lambda k: distribution[k])
        count = distribution[majority_position]
        total = sum(distribution.values())
        pct = (count / total * 100) if total > 0 else 0

        return (
            f"Prediction: '{majority_position}' — held by {count}/{total} agents "
            f"({pct:.0f}%) at simulation end."
        )

    def _detect_causal_chains(self) -> list[CausalChain]:
        """Detect agents whose early adoption of the majority position signals influence.

        An agent qualifies as a causal chain candidate if:
        1. Their final normalized position matches the overall majority cluster.
        2. They held that position before 50% of the simulation elapsed.
        """
        if not self.round_states:
            return []

        final_state = self.round_states[-1]
        if not final_state.opinions:
            return []

        distribution = self._detector.get_opinion_distribution(final_state.opinions)
        if not distribution:
            return []

        majority_position = max(distribution, key=lambda k: distribution[k])
        midpoint = len(self.round_states) / 2.0
        chains: list[CausalChain] = []

        for agent_id, persona in self.personas.items():
            # Trace this agent's positions across rounds
            positions: list[str] = []
            confidences: list[float] = []
            held_majority_early = False

            for idx, state in enumerate(self.round_states):
                opinion = state.opinions.get(agent_id)
                if opinion is None:
                    positions.append("")
                    confidences.append(0.0)
                    continue

                norm_pos = normalize_position(opinion.position)
                positions.append(norm_pos)
                confidences.append(opinion.confidence)

                # Check if they held majority position before midpoint
                if norm_pos == majority_position and idx < midpoint:
                    held_majority_early = True

            # Must have final position matching majority AND held it early
            final_opinion = final_state.opinions.get(agent_id)
            if final_opinion is None:
                continue

            final_norm = normalize_position(final_opinion.position)
            if final_norm == majority_position and held_majority_early:
                chains.append(
                    CausalChain(
                        agent_id=agent_id,
                        agent_name=persona.name,
                        influence_path=positions,
                        final_position=final_norm,
                        confidence_trend=confidences,
                    )
                )

        return chains

    def _detect_divergence_points(self) -> list[DivergencePoint]:
        """Detect rounds where opinion clusters change significantly.

        A divergence is when:
        - The top-2 clusters swap size ordering, OR
        - A new cluster exceeds 15% of agents that wasn't in the prior round.
        """
        if len(self.round_states) < 2:
            return []

        divergences: list[DivergencePoint] = []
        prev_dist: dict[str, int] | None = None

        for state in self.round_states:
            if not state.opinions:
                prev_dist = {}
                continue

            dist = self._detector.get_opinion_distribution(state.opinions)
            total = sum(dist.values())

            if prev_dist is not None and total > 0:
                # Get top-2 from current and previous
                sorted_curr = sorted(dist.items(), key=lambda x: -x[1])
                sorted_prev = sorted(prev_dist.items(), key=lambda x: -x[1])

                # Check for top-2 swap
                if len(sorted_curr) >= 2 and len(sorted_prev) >= 2:
                    curr_top = sorted_curr[0][0]
                    curr_second = sorted_curr[1][0]
                    prev_top = sorted_prev[0][0]

                    if curr_top != prev_top and curr_top == sorted_prev[1][0] if len(sorted_prev) >= 2 else False:
                        divergences.append(
                            DivergencePoint(
                                round_number=state.round_number,
                                position_a=sorted_curr[0][0],
                                position_b=sorted_curr[1][0],
                                agent_count_a=sorted_curr[0][1],
                                agent_count_b=sorted_curr[1][1],
                                resolution="cluster_swap",
                            )
                        )

                # Check for new cluster above 15%
                threshold = 0.15
                for pos, count in dist.items():
                    if pos not in prev_dist and (count / total) >= threshold:
                        # New cluster emerged above 15%
                        top_pos = sorted_curr[0][0] if sorted_curr else pos
                        divergences.append(
                            DivergencePoint(
                                round_number=state.round_number,
                                position_a=top_pos,
                                position_b=pos,
                                agent_count_a=sorted_curr[0][1] if sorted_curr else count,
                                agent_count_b=count,
                                resolution="new_cluster_emerged",
                            )
                        )

            prev_dist = dist

        return divergences

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_report(self) -> PredictionReport:
        """Orchestrate all analysis and produce a fully-populated PredictionReport."""
        confidence_low, confidence_mid, confidence_high = self._compute_confidence_interval()
        prediction_summary = self._extract_prediction_summary()
        causal_chains = self._detect_causal_chains()
        divergence_points = self._detect_divergence_points()

        # Opinion distribution from final round
        opinion_distribution: dict[str, int] = {}
        convergence_score = 0.0
        if self.round_states:
            final_state = self.round_states[-1]
            if final_state.opinions:
                opinion_distribution = self._detector.get_opinion_distribution(
                    final_state.opinions
                )
            convergence_score = final_state.convergence_score or 0.0

        return PredictionReport(
            prediction_summary=prediction_summary,
            confidence_low=confidence_low,
            confidence_mid=confidence_mid,
            confidence_high=confidence_high,
            causal_chains=causal_chains,
            divergence_points=divergence_points,
            total_rounds=len(self.round_states),
            stop_reason=self.stop_reason,
            convergence_score=convergence_score,
            opinion_distribution=opinion_distribution,
            simulation_config={
                "provider": self.config.provider,
                "model": self.config.model,
                "max_rounds": self.config.max_rounds,
                "convergence_threshold": self.config.convergence_threshold,
                "key_agent_count": self.config.key_agent_count,
                "crowd_agent_count": self.config.crowd_agent_count,
            },
            generated_at=datetime.now(tz=timezone.utc).isoformat(),
        )

    def render_markdown(self, report: PredictionReport) -> str:
        """Render a human-readable markdown report with all required sections."""
        sections: list[str] = []

        # --- Executive Summary ---
        sections.append("## Executive Summary\n")
        sections.append(report.prediction_summary or "_No prediction available._")
        sections.append("")
        sections.append(f"- **Stop Reason:** {report.stop_reason}")
        sections.append(f"- **Total Rounds:** {report.total_rounds}")
        sections.append(f"- **Convergence Score:** {report.convergence_score:.2f}")
        sections.append("")

        # --- Confidence Assessment ---
        sections.append("## Confidence Assessment\n")
        sections.append(f"| Metric | Value |")
        sections.append(f"|--------|-------|")
        sections.append(f"| Low    | {report.confidence_low:.3f} |")
        sections.append(f"| Mid    | {report.confidence_mid:.3f} |")
        sections.append(f"| High   | {report.confidence_high:.3f} |")
        sections.append("")
        sections.append(
            f"Confidence interval: [{report.confidence_low:.2f}, "
            f"{report.confidence_high:.2f}] centered on {report.confidence_mid:.2f}."
        )
        sections.append("")

        # --- Opinion Distribution ---
        sections.append("## Opinion Distribution\n")
        if report.opinion_distribution:
            sections.append("| Position | Agent Count |")
            sections.append("|----------|-------------|")
            for pos, count in sorted(
                report.opinion_distribution.items(), key=lambda x: -x[1]
            ):
                sections.append(f"| {pos} | {count} |")
        else:
            sections.append("_No opinion data available._")
        sections.append("")

        # --- Key Agent Influence ---
        sections.append("## Key Agent Influence\n")
        if report.causal_chains:
            for chain in report.causal_chains:
                sections.append(
                    f"- **{chain.agent_name}** (`{chain.agent_id}`): "
                    f"held '{chain.final_position}' early → influenced convergence. "
                    f"Confidence trend: {' → '.join(f'{c:.1f}' for c in chain.confidence_trend[-5:])}"
                )
        else:
            sections.append("_No significant causal chains detected._")
        sections.append("")

        # --- Divergence Timeline ---
        sections.append("## Divergence Timeline\n")
        if report.divergence_points:
            sections.append("| Round | Position A | Position B | Counts | Resolution |")
            sections.append("|-------|-----------|-----------|--------|------------|")
            for dp in report.divergence_points:
                sections.append(
                    f"| {dp.round_number} | {dp.position_a} | {dp.position_b} "
                    f"| {dp.agent_count_a} vs {dp.agent_count_b} | {dp.resolution} |"
                )
        else:
            sections.append("_No divergence points detected._")
        sections.append("")

        # --- Methodology Notes ---
        sections.append("## Methodology Notes\n")
        sections.append("This report was generated by pure data analysis of simulation outputs.")
        sections.append("No additional LLM calls were made during report generation.")
        sections.append("")
        if report.simulation_config:
            sections.append("**Simulation Parameters:**\n")
            for key, value in report.simulation_config.items():
                sections.append(f"- `{key}`: {value}")
        sections.append("")
        sections.append(f"_Generated at: {report.generated_at}_")

        return "\n".join(sections)
