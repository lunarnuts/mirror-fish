"""Engine subpackage — simulation execution engine.

Re-exports:
    GlobalQueue                  — async priority work queue
    Worker                       — stateless task processor
    WorkerPool                   — manages N workers with dynamic scaling
    PoolStats                    — aggregate pool statistics dataclass
    RoundController              — orchestrates synchronous round execution
    ContextBuilder               — resolves WorkItems into AgentTasks
    ConvergenceDetector          — tracks opinion convergence across rounds
    StopSignal                   — combines convergence + round cap stop logic
    build_simulation_stack       — factory for pre-wired (controller, pool) pairs
    determine_interaction_targets — selects per-round interaction targets
    parse_agent_response         — parse single-agent structured output
    ParsedResponse               — parsed response dataclass
    RelationshipGraphV2          — directed typed graph (v2 engine)
    route_private_messages       — ally-only private message routing (v2)
    build_public_pool            — public statement pool excluding SILENT (v2)
    build_feed_input             — per-agent authorized feed assembly (v2)
    FeedInput                    — authorized feed data model (v2)
    FeedAgent                    — LLM/rule-based feed curation (v2)
"""

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.convergence import ConvergenceDetector
from mirrorfish.engine.factory import build_simulation_stack
from mirrorfish.engine.feed_agent import FeedAgent
from mirrorfish.engine.graph import RelationshipGraphV2
from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.engine.output_parser import ParsedResponse, parse_agent_response
from mirrorfish.engine.pool import PoolStats, WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.engine.routing import (
    FeedInput,
    build_feed_input,
    build_public_pool,
    route_private_messages,
)
from mirrorfish.engine.stop_signal import StopSignal
from mirrorfish.engine.worker import Worker

__all__ = [
    "ContextBuilder",
    "ConvergenceDetector",
    "FeedAgent",
    "FeedInput",
    "GlobalQueue",
    "ParsedResponse",
    "PoolStats",
    "RelationshipGraphV2",
    "RoundController",
    "StopSignal",
    "Worker",
    "WorkerPool",
    "build_feed_input",
    "build_public_pool",
    "build_simulation_stack",
    "determine_interaction_targets",
    "parse_agent_response",
    "route_private_messages",
]
