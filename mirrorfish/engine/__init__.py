"""Engine subpackage — simulation execution engine.

Re-exports:
    GlobalQueue  — async priority work queue
    Worker       — stateless task processor
    WorkerPool   — manages N workers with dynamic scaling
    PoolStats    — aggregate pool statistics dataclass
"""

from mirrorfish.engine.pool import PoolStats, WorkerPool
from mirrorfish.engine.queue import GlobalQueue
from mirrorfish.engine.worker import Worker

__all__ = ["GlobalQueue", "PoolStats", "Worker", "WorkerPool"]
