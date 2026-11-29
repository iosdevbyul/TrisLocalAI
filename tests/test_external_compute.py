import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from time import monotonic, sleep

import pytest

from tris_local_ai import (
    Configuration,
    InferenceRequest,
    InferenceResponse,
    InvalidRequest,
    Message,
)
from tris_local_ai.coordinator import CoordinatorClient, _encode, _read, _Server
from tris_local_ai.recovery import recover
from tris_local_ai.request_queue import CoordinatorUnavailable, QueueExpired, RequestQueue


class Engine:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        self.calls.append(request.messages[0].content)
        return InferenceResponse(request.model, "ok")


def request(label: str = "infer") -> InferenceRequest:
    return InferenceRequest("fake", (Message("user", label),))


@contextmanager
def running(
    *, max_seconds: float = 10.0,
) -> Iterator[tuple[Configuration, RequestQueue, Engine]]:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory), reservation_max_seconds=max_seconds)
        engine = Engine()
        queue = RequestQueue(
            engine, reservation_max_seconds=max_seconds,
            reservation_marker=config.state_dir / "external-compute-active",
        )
        with _Server(config.state_dir / "coordinator.sock", queue, config, engine) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                yield config, queue, engine
            finally:
                server.shutdown()
                worker.join(5)
                queue.close()


def wait_halted(queue: RequestQueue) -> None:
    deadline = monotonic() + 5
    while not queue.halted:
        assert monotonic() < deadline
        sleep(0.01)


def test_shared_fifo_and_explicit_release() -> None:
    engine = Engine()
    queue = RequestQueue(engine, reservation_max_seconds=10)
    try:
        first = queue.reserve("training-a", "training")
        first.granted.result(3)
        after = queue.submit(request("after"), "inference")
        last = queue.reserve("training-b", "training")
        assert engine.calls == []
        assert not last.granted.done()
        with pytest.raises(InvalidRequest):
            queue.submit(request(), "training-a")
        first.finish(released=True)
        first.completed.result(3)
        assert after.result(3).content == "ok"
        last.granted.result(3)
        assert engine.calls == ["after"]
        last.finish(released=True)
        last.completed.result(3)
        records = queue.diagnostics.snapshot()["history"]
        assert [r["kind"] for r in records] == [
            "external_compute", "inference", "external_compute",
        ]
        assert all(a["finished"] <= b["started"] for a, b in pairwise(records))
    finally:
        queue.close()


def test_pending_expiry_does_not_halt_or_grant() -> None:
    engine = Engine()
    queue = RequestQueue(engine, admission=lambda: False, queue_timeout=0.05, poll_seconds=0.01)
    try:
        reservation = queue.reserve("training", "training")
        with pytest.raises(QueueExpired):
            reservation.granted.result(3)
        assert not queue.halted
        assert engine.calls == []
    finally:
        queue.close()


def test_ipc_normal_release_and_nested_rejection() -> None:
    with running() as (config, queue, engine):
        client = CoordinatorClient(config, "training")
        marker = config.state_dir / "external-compute-active"
        with client.reserve_compute("training") as identifier:
            assert marker.exists()
            assert client.status()["live"][0]["request_id"] == identifier
            with pytest.raises(InvalidRequest):
                CoordinatorClient(config, "other-label").infer(request())
            with pytest.raises(InvalidRequest), client.reserve_compute("nested"):
                pass
            after = queue.submit(request(), "other-process")
            assert not after.done()
            assert engine.calls == []
        assert not marker.exists()
        assert after.result(3).content == "ok"
        assert client.infer(request()).content == "ok"
        assert not queue.halted


def test_exception_leaves_uncertain_marker() -> None:
    with running() as (config, queue, engine):
        with (
            pytest.raises(RuntimeError, match="training failed"),
            CoordinatorClient(config, "training").reserve_compute("training"),
        ):
            raise RuntimeError("training failed")
        wait_halted(queue)
        assert (config.state_dir / "external-compute-active").exists()
        assert engine.calls == []
        with pytest.raises(CoordinatorUnavailable):
            queue.submit(request())


def test_expired_active_reservation_never_releases_slot() -> None:
    with running(max_seconds=0.1) as (config, queue, engine):
        with (
            pytest.raises(CoordinatorUnavailable),
            CoordinatorClient(config, "training").reserve_compute("training"),
        ):
            wait_halted(queue)
        assert (config.state_dir / "external-compute-active").exists()
        assert engine.calls == []


def test_killed_caller_halts_and_blocks_other_work() -> None:
    with running() as (config, queue, engine):
        child = subprocess.Popen(
            [sys.executable, "-c", """
import sys, time
from pathlib import Path
from tris_local_ai import Configuration
from tris_local_ai.coordinator import CoordinatorClient
config = Configuration(state_dir=Path(sys.argv[1]))
with CoordinatorClient(config, "child").reserve_compute("training"):
    (config.state_dir / "granted").touch()
    time.sleep(60)
""", str(config.state_dir)],
        )
        try:
            deadline = monotonic() + 5
            while not (config.state_dir / "granted").exists():
                assert child.poll() is None and monotonic() < deadline
                sleep(0.02)
            after = queue.submit(request(), "waiting")
            child.kill()
            child.wait(5)
            wait_halted(queue)
            with pytest.raises(CoordinatorUnavailable):
                after.result(3)
            assert engine.calls == []
            assert (config.state_dir / "external-compute-active").exists()
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(5)


def test_recovery_requires_external_confirmation(tmp_path: Path) -> None:
    path = tmp_path / "state"
    path.mkdir(mode=0o700)
    config = Configuration(state_dir=path)
    marker = path / "external-compute-active"
    marker.touch()
    (path / "unclean-shutdown").touch()
    with pytest.raises(ValueError, match="external compute"):
        recover(config, confirmed_idle=True)
    assert marker.exists()
    assert recover(config, confirmed_idle=True, confirmed_external_idle=True)
    assert not marker.exists()
    assert not (path / "unclean-shutdown").exists()


def test_release_requires_grant_token() -> None:
    with running() as (config, queue, engine), socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(3)
        connection.connect(str(config.state_dir / "coordinator.sock"))
        with connection.makefile("rb") as stream:
            connection.sendall(_encode({"operation": "negotiate"}))
            assert _read(stream)["ok"]
            connection.sendall(_encode({
                "operation": "reserve_compute", "protocol_version": 2,
                "client": "raw", "workload": "training",
            }))
            grant = _read(stream)
            assert grant["ok"]
            assert grant["deadline_monotonic"] > monotonic()
            connection.sendall(_encode({
                "operation": "release_compute", "release_token": "wrong",
            }))
            assert not _read(stream)["ok"]
        wait_halted(queue)
        assert engine.calls == []
        assert (config.state_dir / "external-compute-active").exists()


def test_expired_grant_never_enters_client_body() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(config.state_dir / "coordinator.sock"))
            listener.listen()

            def expired_server() -> None:
                conn, _ = listener.accept()
                with conn, conn.makefile("rb") as stream:
                    conn.settimeout(3)
                    _read(stream)
                    conn.sendall(_encode({
                        "ok": True, "protocol_version": 2,
                        "capabilities": ["external_compute_reservation"],
                    }))
                    _read(stream)
                    conn.sendall(_encode({
                        "ok": True, "request_id": "expired",
                        "deadline_monotonic": monotonic() - 1,
                        "release_token": "token",
                    }))

            worker = threading.Thread(target=expired_server)
            worker.start()
            try:
                with (
                    pytest.raises(CoordinatorUnavailable, match="Expired or invalid"),
                    CoordinatorClient(config).reserve_compute("training"),
                ):
                    pytest.fail("Expired grant entered body")
            finally:
                worker.join(5)
