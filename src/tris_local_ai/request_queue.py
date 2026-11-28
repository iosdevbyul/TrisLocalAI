"""Bounded FIFO admission with one inference worker."""
from concurrent.futures import Future
from queue import Full, Queue
from threading import Lock, Thread
from typing import NamedTuple

from .engine import AIEngine, InferenceRequest, InferenceResponse
from .exceptions import HTTPError, LocalAIError, ProtocolError


class QueueFull(LocalAIError):
    pass


class QueueExpired(LocalAIError):
    pass


class CoordinatorUnavailable(LocalAIError):
    pass


class _Job(NamedTuple):
    request: InferenceRequest
    future: Future[InferenceResponse]


class RequestQueue:
    def __init__(self, engine: AIEngine, max_pending: int = 32) -> None:
        if max_pending < 1:
            raise ValueError("max_pending must be positive")
        self._engine = engine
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
                self._queue.put_nowait(_Job(request, future))
            except Full as exc:
                raise QueueFull("Inference queue is full") from exc
            return future

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if not job.future.set_running_or_notify_cancel():
                    continue
                with self._guard:
                    halted = self._halted
                if halted:
                    job.future.set_exception(CoordinatorUnavailable("Inference outcome unknown"))
                    continue
                try:
                    response = self._engine.infer(job.request)
                except (HTTPError, ProtocolError) as exc:
                    # A server-side failure may still leave work running; fail closed.
                    with self._guard:
                        self._halted = True
                    job.future.set_exception(exc)
                except Exception as exc:
                    with self._guard:
                        self._halted = True
                    job.future.set_exception(exc)
                else:
                    job.future.set_result(response)
            finally:
                self._queue.task_done()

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
