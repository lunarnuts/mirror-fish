"""Engine subpackage — simulation execution engine.

Re-exports:
    GlobalQueue                  — async priority work queue
    Worker                       — stateless task processor
    WorkerPool                   — manages N workers with dynamic scaling
    PoolStats                    — aggregate pool statistics dataclass
    RoundController              — orchestrates synchronous round execution
    ContextBuilder               — resolves WorkItems into AgentTasks
    determine_interaction_targets — selects per-round interaction targets
    parse_agent_response         — parse single-agent structured output
    ParsedResponse               — parsed response dataclass
"""

from mirrorfish.engine.context_builder import ContextBuilder
from mirrorfish.engine.interaction import determine_interaction_targets
from mirrorfish.engine.output_parser import ParsedResponse, parse_agent_response
from mirrorfish.engine.pool import PoolStats, WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.engine.worker import Worker

__all__ = [
    "ContextBuilder",
    "GlobalQueue",
    "ParsedResponse",
    "PoolStats",
    "RoundController",
    "Worker",
    "WorkerPool",
    "determine_interaction_targets",
    "parse_agent_response",
]
