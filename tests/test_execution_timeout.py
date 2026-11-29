import socket
import tempfile
import threading
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import pytest

from tris_local_ai import (
    Configuration,
    ExecutionTimedOut,
    InferenceRequest,
    InferenceResponse,
    InvalidRequest,
    Message,
    OllamaClient,
)
from tris_local_ai.coordinator import CoordinatorClient, _encode, _read, _Server
from tris_local_ai.request_queue import CoordinatorUnavailable, QueueExpired, RequestQueue


def request(limit: float | None = None) -> InferenceRequest:
    return InferenceRequest(
        "fake", (Message("user", "hello"),), execution_timeout_seconds=limit,
    )


class BlockingEngine:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        self.calls += 1
        self.started.set()
        if not self.release.wait(5):
            raise RuntimeError("Test engine did not receive release")
        return InferenceResponse(request.model, "late response")


@pytest.mark.parametrize("limit", [0, -1, True, float("nan"), float("inf"), 86401, "10"])
def test_invalid_execution_limit(limit: Any) -> None:
    with pytest.raises(InvalidRequest):
        request(limit)


def test_deadline_blocks_following_inference_and_reservation() -> None:
    engine = BlockingEngine()
    queue = RequestQueue(engine)
    try:
        first = queue.submit(request(0.3), "first")
        assert engine.started.wait(2)
        second = queue.submit(request(), "second")
        reservation = queue.reserve("training", "ml-training")
        with pytest.raises(ExecutionTimedOut):
            first.result(2)
        assert queue.halted
        assert engine.calls == 1
        assert not second.done()
        assert not reservation.granted.done()
        assert queue.diagnostics.snapshot()["live"][0]["state"] == "execution_timeout_unknown"
        with pytest.raises(CoordinatorUnavailable):
            queue.submit(request())
        with pytest.raises(CoordinatorUnavailable):
            queue.reserve("new", "training")
        engine.release.set()
        with pytest.raises(CoordinatorUnavailable):
            second.result(2)
        with pytest.raises(CoordinatorUnavailable):
            reservation.granted.result(2)
        records = queue.diagnostics.snapshot()["history"]
        assert records[0]["state"] == "failed"
        assert records[0]["error"] == "ExecutionTimedOut"
        assert records[0]["execution_timeout_seconds"] == 0.3
        assert engine.calls == 1
    finally:
        engine.release.set()
        queue.close()


def test_queue_wait_does_not_consume_execution_deadline() -> None:
    engine = BlockingEngine()
    admitted = threading.Event()
    queue = RequestQueue(engine, admission=admitted.is_set, poll_seconds=0.01)
    try:
        future = queue.submit(request(0.2))
        sleep(0.3)
        assert not future.done()
        assert not engine.started.is_set()
        engine.release.set()
        admitted.set()
        assert future.result(2).content == "late response"
        assert not queue.halted
    finally:
        admitted.set()
        engine.release.set()
        queue.close()


def test_queue_expiration_and_execution_ceiling() -> None:
    engine = BlockingEngine()
    queue = RequestQueue(
        engine, admission=lambda: False, queue_timeout=0.05, poll_seconds=0.01,
        max_execution_timeout_seconds=1,
    )
    try:
        with pytest.raises(InvalidRequest):
            queue.submit(request(2))
        with pytest.raises(QueueExpired):
            queue.submit(request(0.1)).result(2)
        assert engine.calls == 0
        assert not queue.halted
    finally:
        queue.close()


def test_ollama_transport_respects_remaining_budget() -> None:
    calls: list[float] = []

    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float,
    ) -> dict[str, Any]:
        calls.append(timeout)
        return {"model": "fake", "message": {"content": "ok"}, "done": True}

    adapter = OllamaClient(transport=transport)
    with pytest.raises(InvalidRequest):
        adapter.infer(request(2))
    queue = RequestQueue(adapter)
    try:
        result = queue.submit(request(2)).result(3)
        assert result.content == "ok"
        assert len(calls) == 1
        assert 0 < calls[0] <= 2
    finally:
        queue.close()


def test_ipc_deadline_and_halt() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory), request_timeout=2)
        engine = BlockingEngine()
        queue = RequestQueue(engine, max_execution_timeout_seconds=2)
        with _Server(config.state_dir / "coordinator.sock", queue, config, engine) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                client = CoordinatorClient(config)
                assert "execution_timeout" in client.status()["capabilities"]
                with pytest.raises(InvalidRequest):
                    client.infer(request(3))
                assert not engine.started.is_set()
                start = monotonic()
                with pytest.raises(ExecutionTimedOut):
                    client.infer(request(0.2))
                assert monotonic() - start < 3
                assert engine.started.is_set()
                assert client.status()["halted"]
                assert not engine.release.is_set()
                with pytest.raises(CoordinatorUnavailable), client.reserve_compute("training"):
                    pytest.fail("Reservation was granted after timeout")
            finally:
                engine.release.set()
                server.shutdown()
                worker.join(5)
                queue.close()


def test_older_coordinator_does_not_receive_timed_request() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))
        path = config.state_dir / "coordinator.sock"
        received: list[dict[str, Any]] = []
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            listener.listen()

            def legacy() -> None:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(3)
                    with connection.makefile("rb") as stream:
                        received.append(_read(stream))
                    connection.sendall(_encode({
                        "ok": True, "protocol_version": 2,
                        "capabilities": ["options", "think", "response_metadata"],
                    }))
                    assert connection.recv(1) == b""

            worker = threading.Thread(target=legacy)
            worker.start()
            try:
                with pytest.raises(InvalidRequest):
                    CoordinatorClient(config).infer(request(1))
            finally:
                worker.join(5)
            assert received == [{"operation": "negotiate"}]
