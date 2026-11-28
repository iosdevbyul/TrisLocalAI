"""Bounded FIFO admission with one inference worker."""
from collections.abc import Callable
from concurrent.futures import Future
from queue import Full, Queue
from threading import Lock, Thread
from time import monotonic, sleep
from typing import NamedTuple

from .engine import AIEngine, InferenceRequest, InferenceResponse
from .exceptions import LocalAIError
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


class RequestQueue:
    def __init__(
        self, engine: AIEngine, max_pending: int = 32,
        admission: Callable[[], bool] | None = None,
        queue_timeout: float = 1800.0, poll_seconds: float = 1.0,
    ) -> None:
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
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

    def submit(self, request: InferenceRequest) -> Future[InferenceResponse]:
        with self._guard:
            if self._closed or self._halted:
                raise CoordinatorUnavailable("Coordinator is not accepting inference")
            future: Future[InferenceResponse] = Future()
            try:
                self._queue.put_nowait(_Job(request, future, monotonic() + self._queue_timeout))
            except Full as exc:
                raise QueueFull("Inference queue is full") from exc
            return future

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if not self._await_admission(job):
                    continue
                if not job.future.set_running_or_notify_cancel():
                    continue
                with self._guard:
                    halted = self._halted
                if halted:
                    job.future.set_exception(CoordinatorUnavailable("Inference outcome unknown"))
                    continue
                try:
                    response = self._engine.infer(job.request)
                except Exception as exc:  # noqa: BLE001 - fail closed for any engine error.
                    with self._guard:
                        self._halted = True
                    job.future.set_exception(exc)
                else:
                    job.future.set_result(response)
            finally:
                self._queue.task_done()

    def _await_admission(self, job: _Job) -> bool:
        failures = 0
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
                permitted = self._admission is None or self._admission()
            except OSError:
                failures += 1
                delay = self._retry.delay(failures)
                if delay is None:
                    if job.future.set_running_or_notify_cancel():
                        job.future.set_exception(CoordinatorUnavailable("Resource probe failed"))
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

    def close(self) -> None:
        with self._guard:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None)
        self._worker.join()
