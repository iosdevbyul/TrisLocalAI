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
    manager = ResourceManager(config, lambda: snapshot, platform="linux")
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


@pytest.mark.parametrize(
    ("memory", "cpu", "swap", "reasons", "warnings"),
    [
        (4, 10, 95, (), ("high_swap_with_memory_headroom",)),
        (3, 90, 95, (), ("high_swap_with_memory_headroom",)),
        (2, 10, 95, ("high_swap",), ()),
        (0, 99, 95, ("low_available_memory", "high_cpu", "high_swap"), ()),
        (4, 99, 95, ("high_cpu",), ("high_swap_with_memory_headroom",)),
        (2, 10, 80, (), ()),
    ],
)
def test_macos_admission(
    memory: int, cpu: float, swap: float, reasons: tuple[str, ...],
    warnings: tuple[str, ...],
) -> None:
    snapshot = ResourceSnapshot(memory * 1024**3, cpu, swap)
    manager = ResourceManager(Configuration(), lambda: snapshot, platform="darwin")
    decision = manager.assess()
    assert decision.reasons == reasons
    assert decision.warnings == warnings
    assert decision.permitted is (not reasons)


def test_admission_reasons_survive_dispatch() -> None:
    ready = Event()
    sampled = Event()

    def sample() -> ResourceSnapshot:
        if ready.is_set():
            return ResourceSnapshot(4 * 1024**3, 10, 95)
        sampled.set()
        return ResourceSnapshot(2 * 1024**3, 10, 95)

    manager = ResourceManager(Configuration(), sample, platform="darwin")
    queue = RequestQueue(Engine(), admission=manager.assess, poll_seconds=0.01)
    try:
        future = queue.submit(InferenceRequest("test", (Message("user", "hello"),)))
        assert sampled.wait(2)
        ready.set()
        assert future.result(2).content == "ok"
        record = queue.diagnostics.snapshot()["history"][0]
        assert record["admission_block_counts"]["high_swap"] >= 1
        assert record["admission_reasons"] == ()
        assert record["admission_warnings"] == ("high_swap_with_memory_headroom",)
        assert record["admission_last_resources"]["swap_percent"] == 95
    finally:
        ready.set()
        queue.close()
