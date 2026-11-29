"""Bounded, thread-safe metadata-only inference diagnostics."""
import json
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic, time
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
    done_reason: str | None = None
    admission_reasons: tuple[str, ...] = ()
    admission_warnings: tuple[str, ...] = ()
    admission_block_counts: dict[str, int] = field(default_factory=dict)
    admission_last_resources: dict[str, Any] | None = None
    kind: str = "inference"
    workload: str | None = None
    model_digest: str | None = None
    ollama_version: str | None = None
    execution_timeout_seconds: float | None = None
    resource_telemetry: dict[str, Any] | None = None
    provider_timings_ns: dict[str, int] | None = None

    def snapshot(self, now: float) -> dict[str, Any]:
        result = asdict(self)
        result["wait_seconds"] = (self.started or self.finished or now) - self.submitted
        result["execution_seconds"] = (
            (self.finished or now) - self.started if self.started is not None else None
        )
        return result


class Diagnostics:
    def __init__(
        self, history_size: int = 100, journal: Path | None = None,
        max_bytes: int = 10 * 1024**2, backups: int = 3,
    ) -> None:
        if max_bytes < 1024 or not 1 <= backups <= 20:
            raise ValueError("Invalid journal retention limits")
        if history_size < 1:
            raise ValueError("History size must be positive")
        self._lock = Lock()
        self._journal = journal
        self._max_bytes = max_bytes
        self._backups = backups
        self._journal_error = False
        self._live: dict[str, RequestRecord] = {}
        self._history: deque[RequestRecord] = deque(maxlen=history_size)
        self._counts: dict[str, int] = {}

    def submitted(
        self, client: str, model: str, *, kind: str = "inference",
        workload: str | None = None, execution_timeout_seconds: float | None = None,
    ) -> str:
        request_id = uuid4().hex
        with self._lock:
            self._live[request_id] = RequestRecord(
                request_id, client, model, monotonic(), kind=kind, workload=workload,
                execution_timeout_seconds=execution_timeout_seconds,
            )
        return request_id

    def state(self, request_id: str, state: str) -> None:
        with self._lock:
            record = self._live[request_id]
            record.state = state
            if state == "running":
                record.started = monotonic()

    def admission(
        self, request_id: str, reasons: tuple[str, ...],
        warnings: tuple[str, ...] = (), resources: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            record = self._live[request_id]
            record.admission_reasons = reasons
            record.admission_warnings = warnings
            record.admission_last_resources = resources
            for reason in reasons:
                counts = record.admission_block_counts
                counts[reason] = counts.get(reason, 0) + 1

    def telemetry(self, request_id: str, summary: dict[str, Any]) -> None:
        with self._lock:
            record = self._live.get(request_id)
            if record is not None:
                record.resource_telemetry = summary

    def finished(
        self, request_id: str, state: str, error: str | None = None,
        prompt_tokens: int | None = None, completion_tokens: int | None = None,
        done_reason: str | None = None,
        model_digest: str | None = None, ollama_version: str | None = None,
        provider_timings_ns: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            record = self._live.pop(request_id)
            record.state = state
            record.finished = monotonic()
            record.error = error
            record.prompt_tokens = prompt_tokens
            record.completion_tokens = completion_tokens
            record.done_reason = done_reason
            record.model_digest = model_digest
            record.ollama_version = ollama_version
            record.provider_timings_ns = provider_timings_ns
            self._history.append(record)
            self._counts[state] = self._counts.get(state, 0) + 1
            self._persist(record)
            return record.resource_telemetry

    def _persist(self, record: RequestRecord) -> None:
        if self._journal is None:
            return
        entry = record.snapshot(monotonic())
        entry["recorded_at_unix"] = time()
        try:
            line = json.dumps(entry, allow_nan=False) + "\n"
            self._rotate(len(line.encode("utf-8")))
            fd = os.open(
                self._journal, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
        except (OSError, ValueError):
            self._journal_error = True

    def _rotate(self, incoming: int) -> None:
        path = self._journal
        if path is None:
            return
        if path.is_symlink():
            raise OSError("Unsafe journal path")
        if not path.exists() or path.stat().st_size + incoming <= self._max_bytes:
            return
        for index in range(self._backups, 0, -1):
            source = path if index == 1 else path.with_name(f"{path.name}.{index - 1}")
            target = path.with_name(f"{path.name}.{index}")
            if source.is_symlink() or target.is_symlink():
                raise OSError("Unsafe journal backup path")
            if source.exists():
                source.replace(target)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = monotonic()
            return {
                "live": [record.snapshot(now) for record in self._live.values()],
                "history": [record.snapshot(now) for record in self._history],
                "counts": dict(self._counts),
                "journal_error": self._journal_error,
            }
