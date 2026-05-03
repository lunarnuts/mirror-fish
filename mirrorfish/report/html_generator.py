"""HTML report generator — renders PredictionReport to single-file HTML with Chart.js."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from mirrorfish.models import AgentPersona, Opinion, RoundState
from mirrorfish.report.schemas import PredictionReport


class HTMLGenerator:
    """Transforms simulation results into an interactive single-file HTML report.

    Uses Jinja2 templates with Chart.js (CDN) for opinion evolution charts,
    agent interaction timeline, and searchable agent browser.
    """

    def __init__(
        self,
        report: PredictionReport,
        rounds: list[RoundState],
        agents: dict[str, AgentPersona],
    ) -> None:
        self.report = report
        self.rounds = rounds
        self.agents = agents
        self._env = Environment(
            loader=PackageLoader("mirrorfish.report", "templates"),
            autoescape=select_autoescape(["html"]),
        )

    # ------------------------------------------------------------------
    # Data preparation — serialize to Chart.js-compatible structures
    # ------------------------------------------------------------------

    def _prepare_opinion_evolution(self) -> list[dict[str, Any]]:
        """Build per-round opinion data for Chart.js line/radar charts.

        Returns a list of round snapshots, each containing agent positions
        and confidence values keyed by agent ID.
        """
        evolution: list[dict[str, Any]] = []
        for rstate in self.rounds:
            round_data: dict[str, Any] = {
                "round": rstate.round_number,
                "opinions": {},
            }
            for agent_id, opinion in rstate.opinions.items():
                round_data["opinions"][agent_id] = {
                    "position": opinion.position,
                    "confidence": opinion.confidence,
                }
            if rstate.convergence_score is not None:
                round_data["convergence_score"] = rstate.convergence_score
            evolution.append(round_data)
        return evolution

    def _prepare_agent_data(self) -> list[dict[str, Any]]:
        """Serialize agent personas for the searchable agent browser."""
        # Get final round opinions for position/confidence columns
        final_opinions: dict[str, Opinion] = {}
        if self.rounds:
            final_opinions = self.rounds[-1].opinions

        agent_list: list[dict[str, Any]] = []
        for agent_id, persona in self.agents.items():
            entry: dict[str, Any] = {
                "id": agent_id,
                "name": persona.name,
                "role": persona.role,
                "background": persona.background,
                "traits": persona.traits,
                "final_position": None,
                "final_confidence": None,
            }
            if agent_id in final_opinions:
                entry["final_position"] = final_opinions[agent_id].position
                entry["final_confidence"] = final_opinions[agent_id].confidence
            if persona.initial_opinion is not None:
                entry["initial_opinion"] = {
                    "position": persona.initial_opinion.position,
                    "confidence": persona.initial_opinion.confidence,
                }
            agent_list.append(entry)
        return agent_list

    def _prepare_interaction_timeline(self) -> list[dict[str, Any]]:
        """Build agent interaction events for timeline visualization.

        Derives interactions from round-over-round opinion changes — if an
        agent's position changed between rounds, that indicates an influence
        event.
        """
        timeline: list[dict[str, Any]] = []
        prev_opinions: dict[str, Opinion] = {}

        for rstate in self.rounds:
            for agent_id, opinion in rstate.opinions.items():
                if agent_id in prev_opinions:
                    prev = prev_opinions[agent_id]
                    if prev.position != opinion.position:
                        timeline.append({
                            "round": rstate.round_number,
                            "agent_id": agent_id,
                            "agent_name": self.agents[agent_id].name
                            if agent_id in self.agents
                            else agent_id,
                            "from_position": prev.position,
                            "to_position": opinion.position,
                            "confidence_delta": round(
                                opinion.confidence - prev.confidence, 3
                            ),
                        })
                prev_opinions[agent_id] = opinion

        return timeline

    def _prepare_report_data(self) -> dict[str, Any]:
        """Serialize PredictionReport fields for template consumption."""
        data = asdict(self.report)
        # Ensure JSON-serializable (dataclass asdict handles nested dataclasses)
        return data

    def _build_template_context(self) -> dict[str, Any]:
        """Assemble full template context with all chart/table data."""
        return {
            "report": self._prepare_report_data(),
            "opinion_evolution": self._prepare_opinion_evolution(),
            "agents": self._prepare_agent_data(),
            "interaction_timeline": self._prepare_interaction_timeline(),
            # Pre-serialized JSON for injection into <script> blocks
            "opinion_evolution_json": json.dumps(
                self._prepare_opinion_evolution(), indent=None
            ),
            "agents_json": json.dumps(self._prepare_agent_data(), indent=None),
            "interaction_timeline_json": json.dumps(
                self._prepare_interaction_timeline(), indent=None
            ),
            "report_json": json.dumps(self._prepare_report_data(), indent=None),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Render the complete HTML report as a string.

        Returns a self-contained HTML document with embedded Chart.js
        visualizations and interactive agent browser.
        """
        template = self._env.get_template("report.html")
        context = self._build_template_context()
        return template.render(**context)

    def write(self, path: str | Path) -> Path:
        """Render and write the HTML report to a file.

        Args:
            path: Destination file path for the HTML report.

        Returns:
            The resolved Path object where the report was written.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        html_content = self.render()
        dest.write_text(html_content, encoding="utf-8")
        return dest
