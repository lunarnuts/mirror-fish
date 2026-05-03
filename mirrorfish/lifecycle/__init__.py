"""Lifecycle subpackage — daemon process, checkpointing, and event streaming."""

from mirrorfish.lifecycle.checkpoint import CheckpointData, CheckpointManager

__all__ = ["CheckpointData", "CheckpointManager"]
