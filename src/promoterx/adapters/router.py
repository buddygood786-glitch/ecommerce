"""Deterministic task router for task-specialized adapters."""

from __future__ import annotations

from .registry import AdapterSpec, Task, get_adapter


class AdapterNotReadyError(RuntimeError):
    """Raised when a registered adapter has no approved trained weights."""


def route_task(task: Task | str, *, require_ready: bool = True) -> AdapterSpec:
    """Resolve a task to its adapter, optionally enforcing deployment readiness."""
    adapter = get_adapter(task)
    if require_ready and not adapter.is_ready:
        raise AdapterNotReadyError(
            f"Adapter '{adapter.task.value}' is registered but not ready; "
            "train, evaluate, and approve weights before activation."
        )
    return adapter
