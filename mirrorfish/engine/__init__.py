"""Engine subpackage — simulation execution engine.

Re-exports:
    GlobalQueue      — async priority work queue
    Worker           — stateless task processor
    WorkerPool       — manages N workers with dynamic scaling
    PoolStats        — aggregate pool statistics dataclass
    RoundController  — orchestrates synchronous round execution
"""

from mirrorfish.engine.pool import PoolStats, WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.round_controller import RoundController
from mirrorfish.engine.worker import Worker

__all__ = ["GlobalQueue", "PoolStats", "RoundController", "Worker", "WorkerPool"]
