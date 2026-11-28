"""Bounded, thread-safe metadata-only inference diagnostics."""
from collections import deque
from dataclasses import asdict, dataclass
from threading import Lock
from time import monotonic
from typing import Any
from uuid import uuid4


@dataclass(slots=True)
class RequestRecord:
    request_id: str
    client: str
    model: str
    submitted: float
    started: float | None = None
    finished: float | None = None
    state: str = "queued"
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def snapshot(self, now: float) -> dict[str, Any]:
        result = asdict(self)
        result["wait_seconds"] = (self.started or self.finished or now) - self.submitted
        result["execution_seconds"] = (
            (self.finished or now) - self.started if self.started is not None else None
        )
        return result


class Diagnostics:
    def __init__(self, history_size: int = 100) -> None:
        if history_size < 1:
            raise ValueError("History size must be positive")
        self._lock = Lock()
        self._live: dict[str, RequestRecord] = {}
        self._history: deque[RequestRecord] = deque(maxlen=history_size)
        self._counts: dict[str, int] = {}

    def submitted(self, client: str, model: str) -> str:
        request_id = uuid4().hex
        with self._lock:
            self._live[request_id] = RequestRecord(request_id, client, model, monotonic())
        return request_id

    def state(self, request_id: str, state: str) -> None:
        with self._lock:
            record = self._live[request_id]
            record.state = state
            if state == "running":
                record.started = monotonic()

    def finished(
        self, request_id: str, state: str, error: str | None = None,
        prompt_tokens: int | None = None, completion_tokens: int | None = None,
    ) -> None:
        with self._lock:
            record = self._live.pop(request_id)
            record.state = state
            record.finished = monotonic()
            record.error = error
            record.prompt_tokens = prompt_tokens
            record.completion_tokens = completion_tokens
            self._history.append(record)
            self._counts[state] = self._counts.get(state, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = monotonic()
            return {
                "live": [record.snapshot(now) for record in self._live.values()],
                "history": [record.snapshot(now) for record in self._history],
                "counts": dict(self._counts),
            }
