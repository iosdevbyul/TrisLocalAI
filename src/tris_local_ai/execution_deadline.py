"""Monotonic execution deadline propagated within the single queue worker."""
from contextvars import ContextVar
from time import monotonic

from .exceptions import ExecutionTimedOut

execution_deadline: ContextVar[float | None] = ContextVar("execution_deadline", default=None)


def remaining_timeout(default: float) -> float:
    deadline = execution_deadline.get()
    if deadline is None:
        return default
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ExecutionTimedOut("Execution deadline elapsed")
    return min(default, remaining)
