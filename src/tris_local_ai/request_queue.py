"""Bounded FIFO admission with one inference worker."""
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import asdict, replace
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread
from time import monotonic, sleep
from typing import NamedTuple

from .diagnostics import Diagnostics
from .engine import AIEngine, InferenceRequest, InferenceResponse
from .exceptions import LocalAIError
from .resource_manager import AdmissionDecision
from .retry_policy import RetryPolicy


class QueueFull(LocalAIError):
    pass


class QueueExpired(LocalAIError):
    pass


class CoordinatorUnavailable(LocalAIError):
    pass


class _Job(NamedTuple):
    request: InferenceRequest
    future: Future[InferenceResponse]
    deadline: float
    request_id: str
    submitted: float


class RequestQueue:
    def __init__(
        self, engine: AIEngine, max_pending: int = 32,
        admission: Callable[[], bool | AdmissionDecision] | None = None,
        queue_timeout: float = 1800.0, poll_seconds: float = 1.0,
        journal: Path | None = None,
        journal_max_bytes: int = 10 * 1024**2, journal_backups: int = 3,
    ) -> None:
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.diagnostics = Diagnostics(
            journal=journal, max_bytes=journal_max_bytes, backups=journal_backups
        )
        self._engine = engine
        self._admission = admission
        self._queue_timeout = queue_timeout
        self._poll_seconds = poll_seconds
        self._retry = RetryPolicy()
        self._queue: Queue[_Job | None] = Queue(maxsize=max_pending)
        self._guard = Lock()
        self._closed = False
        self._halted = False
        self._worker = Thread(target=self._run, name="tris-local-ai-worker")
        self._worker.start()

    def submit(
        self, request: InferenceRequest, client: str = "anonymous"
    ) -> Future[InferenceResponse]:
        with self._guard:
            if self._closed or self._halted:
                raise CoordinatorUnavailable("Coordinator is not accepting inference")
            future: Future[InferenceResponse] = Future()
            submitted = monotonic()
            request_id = self.diagnostics.submitted(client, request.model)
            try:
                self._queue.put_nowait(
                    _Job(request, future, submitted + self._queue_timeout, request_id, submitted)
                )
            except Full as exc:
                self.diagnostics.finished(request_id, "rejected", "QueueFull")
                raise QueueFull("Inference queue is full") from exc
            return future

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if not self._await_admission(job):
                    if job.future.cancelled():
                        self.diagnostics.finished(job.request_id, "cancelled")
                    else:
                        error = job.future.exception()
                        self.diagnostics.finished(job.request_id, "rejected", type(error).__name__)
                    continue
                if not job.future.set_running_or_notify_cancel():
                    self.diagnostics.finished(job.request_id, "cancelled")
                    continue
                with self._guard:
                    halted = self._halted
                if halted:
                    self.diagnostics.finished(job.request_id, "rejected", "CoordinatorUnavailable")
                    job.future.set_exception(CoordinatorUnavailable("Inference outcome unknown"))
                    continue
                self.diagnostics.state(job.request_id, "running")
                started = monotonic()
                try:
                    response = self._engine.infer(job.request)
                except Exception as exc:  # noqa: BLE001 - fail closed for any engine error.
                    with self._guard:
                        self._halted = True
                    self.diagnostics.finished(job.request_id, "failed", type(exc).__name__)
                    job.future.set_exception(exc)
                else:
                    finished = monotonic()
                    response = replace(
                        response, request_id=job.request_id,
                        queue_duration_ms=(started - job.submitted) * 1000,
                        inference_duration_ms=(finished - started) * 1000,
                    )
                    self.diagnostics.finished(
                        job.request_id, "completed", prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        done_reason=response.done_reason,
                    )
                    job.future.set_result(response)
            finally:
                self._queue.task_done()

    def _await_admission(self, job: _Job) -> bool:
        failures = 0
        self.diagnostics.state(job.request_id, "waiting_resources")
        while not job.future.cancelled():
            with self._guard:
                halted = self._halted
            if halted or monotonic() >= job.deadline:
                if job.future.set_running_or_notify_cancel():
                    error = (
                        CoordinatorUnavailable("Inference outcome unknown") if halted
                        else QueueExpired("Queue deadline expired")
                    )
                    job.future.set_exception(error)
                return False
            try:
                decision = True if self._admission is None else self._admission()
                if isinstance(decision, AdmissionDecision):
                    permitted = decision.permitted
                    self.diagnostics.admission(
                        job.request_id, decision.reasons, decision.warnings,
                        asdict(decision.snapshot),
                    )
                else:
                    permitted = decision
                    self.diagnostics.admission(
                        job.request_id, () if permitted else ("admission_denied",)
                    )
            except OSError:
                self.diagnostics.admission(job.request_id, ("resource_probe_error",))
                failures += 1
                delay = self._retry.delay(failures)
                if delay is None:
                    if job.future.set_running_or_notify_cancel():
                        job.future.set_exception(CoordinatorUnavailable("Resource probe failed"))
                    return False
            except Exception as exc:  # noqa: BLE001 - keep worker alive on probe failures.
                self.diagnostics.admission(job.request_id, ("resource_probe_error",))
                if job.future.set_running_or_notify_cancel():
                    job.future.set_exception(CoordinatorUnavailable(type(exc).__name__))
                return False
            else:
                failures = 0
                if permitted:
                    if monotonic() < job.deadline:
                        return True
                    continue
                delay = self._poll_seconds
            sleep(min(delay, max(0.0, job.deadline - monotonic())))
        return False

    @property
    def halted(self) -> bool:
        with self._guard:
            return self._halted

    def stop_accepting(self) -> None:
        with self._guard:
            self._closed = True

    def close(self) -> None:
        self.stop_accepting()
        if self._worker.is_alive():
            self._queue.put(None)
            self._worker.join()
