import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from itertools import pairwise
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import pytest

from tris_local_ai import (
    ComputeLease,
    Configuration,
    InferenceRequest,
    InferenceResponse,
    InvalidRequest,
    Message,
)
from tris_local_ai.coordinator import (
    CoordinatorClient,
    _encode,
    _parse_compute_lease,
    _read,
    _Server,
)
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


def test_compute_lease_monotonic_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    lease = ComputeLease("id", "training", 20.0, 120.0)
    monkeypatch.setattr("tris_local_ai.reservation.monotonic", lambda: 100.0)
    assert lease.remaining_seconds() == 20.0
    assert not lease.expired
    monkeypatch.setattr("tris_local_ai.reservation.monotonic", lambda: 119.5)
    assert lease.remaining_seconds() == 0.5
    monkeypatch.setattr("tris_local_ai.reservation.monotonic", lambda: 120.0)
    assert lease.expired
    monkeypatch.setattr("tris_local_ai.reservation.monotonic", lambda: 121.0)
    assert lease.remaining_seconds() == 0.0
    with pytest.raises(FrozenInstanceError):
        lease.deadline_monotonic = 140.0  # type: ignore[misc]


def test_lease_and_legacy_share_reservation_contract() -> None:
    with running(max_seconds=15.0) as (config, queue, engine):
        client = CoordinatorClient(config, "training")
        assert "compute_reservation_lease" in client.status()["capabilities"]
        marker = config.state_dir / "external-compute-active"
        before = monotonic()
        with client.reserve_compute_lease("ml-training") as lease:
            assert isinstance(lease, ComputeLease)
            assert lease.workload == "ml-training"
            assert lease.max_seconds == 15.0
            assert before + 15.0 <= lease.deadline_monotonic <= monotonic() + 15.0
            assert 0 < lease.remaining_seconds() <= 15.0
            assert not lease.expired
            assert marker.exists()
            assert client.status()["live"][0]["request_id"] == lease.request_id
            with pytest.raises(InvalidRequest), client.reserve_compute("nested"):
                pass
            with pytest.raises(InvalidRequest), client.reserve_compute_lease("nested"):
                pass
            after = queue.submit(request(), "other-process")
            assert not after.done()
            assert engine.calls == []
        assert not marker.exists()
        assert after.result(3).content == "ok"
        with client.reserve_compute("legacy") as identifier:
            assert type(identifier) is str
            assert identifier != lease.request_id
            assert marker.exists()
        assert not marker.exists()
        assert not queue.halted


def test_lease_expiry_keeps_marker_and_blocks_work() -> None:
    with running(max_seconds=1.0) as (config, queue, engine):
        client = CoordinatorClient(config, "training")
        with pytest.raises(CoordinatorUnavailable), client.reserve_compute_lease("training") as lease:
            wait_halted(queue)
            assert lease.expired
            assert lease.remaining_seconds() == 0.0
        assert (config.state_dir / "external-compute-active").exists()
        assert engine.calls == []
        with pytest.raises(CoordinatorUnavailable):
            queue.submit(request())


@pytest.mark.parametrize(("deadline", "maximum"), [
    (None, 20), (120, None), (True, 20), (120, True),
    ("120", 20), (120, "20"), (float("nan"), 20),
    (120, float("inf")), (float("inf"), 20),
    (120, float("nan")), (10**1000, 20), (120, 10**1000),
    (100, 20), (99, 20), (120, 0), (120, -1), (121, 20),
])
def test_invalid_lease_timing_rejected(
    monkeypatch: pytest.MonkeyPatch, deadline: Any, maximum: Any,
) -> None:
    monkeypatch.setattr("tris_local_ai.coordinator.monotonic", lambda: 100.0)
    with pytest.raises(CoordinatorUnavailable, match="Expired or invalid"):
        _parse_compute_lease(
            {"deadline_monotonic": deadline, "max_seconds": maximum}, "id", "training",
        )


@pytest.mark.parametrize("new_api", [False, True])
def test_legacy_coordinator_capability_compatibility(new_api: bool) -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))
        received: list[dict[str, Any]] = []
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(config.state_dir / "coordinator.sock"))
            listener.listen()

            def legacy_server() -> None:
                conn, _ = listener.accept()
                with conn, conn.makefile("rb") as stream:
                    conn.settimeout(3)
                    received.append(_read(stream))
                    conn.sendall(_encode({
                        "ok": True, "protocol_version": 2,
                        "capabilities": ["external_compute_reservation"],
                    }))
                    if new_api:
                        assert stream.read(1) == b""
                        return
                    received.append(_read(stream))
                    conn.sendall(_encode({
                        "ok": True, "request_id": "legacy-id", "max_seconds": 10,
                        "deadline_monotonic": monotonic() + 10,
                        "release_token": "legacy-token",
                    }))
                    received.append(_read(stream))
                    conn.sendall(_encode({"ok": True, "released": True}))

            worker = threading.Thread(target=legacy_server)
            worker.start()
            client = CoordinatorClient(config)
            try:
                if new_api:
                    with pytest.raises(InvalidRequest), client.reserve_compute_lease("training"):
                        pytest.fail("Unsupported lease capability entered body")
                else:
                    with client.reserve_compute("training") as identifier:
                        assert identifier == "legacy-id"
            finally:
                worker.join(5)
            assert not worker.is_alive()
            assert received[0] == {"operation": "negotiate"}
            if new_api:
                assert len(received) == 1
            else:
                assert received[1]["operation"] == "reserve_compute"
                assert received[2] == {
                    "operation": "release_compute", "release_token": "legacy-token",
                }


def test_malformed_lease_grant_never_enters_body() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(config.state_dir / "coordinator.sock"))
            listener.listen()

            def invalid_server() -> None:
                conn, _ = listener.accept()
                with conn, conn.makefile("rb") as stream:
                    conn.settimeout(3)
                    _read(stream)
                    conn.sendall(_encode({
                        "ok": True, "protocol_version": 2,
                        "capabilities": [
                            "external_compute_reservation", "compute_reservation_lease",
                        ],
                    }))
                    _read(stream)
                    conn.sendall(_encode({
                        "ok": True, "request_id": "malformed",
                        "deadline_monotonic": monotonic() + 10,
                        "release_token": "token",
                    }))
                    assert stream.read(1) == b""

            worker = threading.Thread(target=invalid_server)
            worker.start()
            try:
                with (
                    pytest.raises(CoordinatorUnavailable, match="Expired or invalid"),
                    CoordinatorClient(config).reserve_compute_lease("training"),
                ):
                    pytest.fail("Malformed grant entered body")
            finally:
                worker.join(5)
            assert not worker.is_alive()
