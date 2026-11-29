"""Bounded FIFO admission with one inference worker."""
import json
import math
import os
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
from .exceptions import InvalidRequest, LocalAIError
from .model_identity import ModelIdentityRejected, ModelIdentityUnverified
from .reservation import Reservation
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


class _ReservationJob(NamedTuple):
    reservation: Reservation
    future: Future[None]
    deadline: float
    request_id: str
    client: str
    workload: str


class RequestQueue:
    def __init__(
        self, engine: AIEngine, max_pending: int = 32,
        admission: Callable[[], bool | AdmissionDecision] | None = None,
        queue_timeout: float = 1800.0, poll_seconds: float = 1.0,
        journal: Path | None = None,
        journal_max_bytes: int = 10 * 1024**2, journal_backups: int = 3,
        reservation_max_seconds: float = 3600.0,
        reservation_marker: Path | None = None,
    ) -> None:
        if not math.isfinite(reservation_max_seconds) or reservation_max_seconds <= 0:
            raise ValueError("Invalid reservation duration")
        self._reservation_max_seconds = reservation_max_seconds
        self._reservation_marker = reservation_marker
        self._reservation_clients: set[str] = set()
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
        self._queue: Queue[_Job | _ReservationJob | None] = Queue(maxsize=max_pending)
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
            if client in self._reservation_clients:
                raise InvalidRequest("Client already has a pending or active reservation")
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

    def reserve(self, client: str, workload: str) -> Reservation:
        with self._guard:
            if self._closed or self._halted:
                raise CoordinatorUnavailable("Coordinator is not accepting work")
            if client in self._reservation_clients:
                raise InvalidRequest("Client already has a pending or active reservation")
            if not isinstance(workload, str) or not 1 <= len(workload) <= 80:
                raise InvalidRequest("Invalid workload label")
            request_id = self.diagnostics.submitted(
                client, "", kind="external_compute", workload=workload,
            )
            reservation = Reservation(request_id, self._reservation_max_seconds)
            try:
                self._queue.put_nowait(_ReservationJob(
                    reservation, reservation.granted, monotonic() + self._queue_timeout,
                    request_id, client, workload,
                ))
            except Full as exc:
                self.diagnostics.finished(request_id, "rejected", "QueueFull")
                raise QueueFull("Compute queue is full") from exc
            self._reservation_clients.add(client)
            return reservation

    def _execute_reservation(self, job: _ReservationJob) -> None:
        reservation = job.reservation
        marker = self._reservation_marker
        try:
            if marker is not None:
                fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump({"request_id": job.request_id, "client": job.client,
                               "workload": job.workload}, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
            reservation.activate()
            if not reservation.wait():
                raise CoordinatorUnavailable("External compute outcome unknown")
            if marker is not None:
                marker.unlink()
        except Exception as exc:  # noqa: BLE001 - no new work on unknown completion.
            with self._guard:
                self._halted = True
            self.diagnostics.finished(job.request_id, "failed", type(exc).__name__)
            error = CoordinatorUnavailable("External compute outcome unknown")
            if not reservation.granted.done():
                reservation.granted.set_exception(error)
            with self._guard:
                self._reservation_clients.discard(job.client)
            reservation.completed.set_exception(error)
        else:
            self.diagnostics.finished(job.request_id, "completed")
            with self._guard:
                self._reservation_clients.discard(job.client)
            reservation.completed.set_result(None)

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
                if isinstance(job, _ReservationJob):
                    self._execute_reservation(job)
                    continue
                started = monotonic()
                try:
                    response = self._engine.infer(job.request)
                    if (
                        (job.request.require_model_identity or job.request.expected_model_digest)
                        and (
                            not response.model_digest or not response.ollama_version
                            or (job.request.expected_model_digest is not None
                                and response.model_digest != job.request.expected_model_digest)
                        )
                    ):
                        raise ModelIdentityUnverified("Missing or mismatched model identity")
                except ModelIdentityRejected as exc:
                    self.diagnostics.finished(job.request_id, "rejected", type(exc).__name__)
                    job.future.set_exception(exc)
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
                        model_digest=response.model_digest, ollama_version=response.ollama_version,
                    )
                    job.future.set_result(response)
            finally:
                if isinstance(job, _ReservationJob) and not job.reservation.completed.done():
                    with self._guard:
                        self._reservation_clients.discard(job.client)
                self._queue.task_done()

    def _await_admission(self, job: _Job | _ReservationJob) -> bool:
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
