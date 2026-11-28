from threading import Event

import pytest

from tris_local_ai import Configuration, InferenceRequest, InferenceResponse, Message
from tris_local_ai.request_queue import QueueExpired, RequestQueue
from tris_local_ai.resource_manager import ResourceManager, ResourceSnapshot
from tris_local_ai.retry_policy import RetryPolicy


class Engine:
    def __init__(self) -> None:
        self.calls = 0

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        self.calls += 1
        return InferenceResponse(request.model, "ok")


@pytest.mark.parametrize(
    ("snapshot", "expected"),
    [
        (ResourceSnapshot(100, 10, 0), True),
        (ResourceSnapshot(99, 10, 0), False),
        (ResourceSnapshot(100, 99, 0), False),
        (ResourceSnapshot(100, 10, 99), False),
    ],
)
def test_resource_limits(snapshot: ResourceSnapshot, expected: bool) -> None:
    config = Configuration(min_available_memory_bytes=100)
    manager = ResourceManager(config, lambda: snapshot)
    assert manager.permits_inference() is expected


def test_wait_then_execute() -> None:
    ready = Event()
    sampled = Event()
    engine = Engine()

    def admission() -> bool:
        sampled.set()
        return ready.is_set()

    queue = RequestQueue(engine, admission=admission, poll_seconds=0.01)
    try:
        future = queue.submit(InferenceRequest("test", (Message("user", "hello"),)))
        assert sampled.wait(2)
        assert engine.calls == 0
        ready.set()
        assert future.result(2).content == "ok"
        assert engine.calls == 1
    finally:
        ready.set()
        queue.close()


def test_resource_deadline_does_not_dispatch() -> None:
    engine = Engine()
    queue = RequestQueue(
        engine, admission=lambda: False, queue_timeout=0.05, poll_seconds=0.01
    )
    try:
        future = queue.submit(InferenceRequest("test", (Message("user", "hello"),)))
        with pytest.raises(QueueExpired):
            future.result(2)
        assert engine.calls == 0
        assert not queue.halted
    finally:
        queue.close()


def test_retry_is_bounded() -> None:
    policy = RetryPolicy(initial_delay=0.5, max_delay=1, max_attempts=4)
    assert [policy.delay(i) for i in range(1, 5)] == [0.5, 1, 1, None]
