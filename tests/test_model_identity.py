import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest

from tris_local_ai import (
    Configuration,
    InferenceRequest,
    InvalidRequest,
    Message,
    ModelIdentityRejected,
    ModelIdentityUnverified,
    OllamaClient,
)
from tris_local_ai.coordinator import CoordinatorClient, _Server
from tris_local_ai.model_lifecycle import LifecycleState, ModelLifecycleManager
from tris_local_ai.request_queue import CoordinatorUnavailable, RequestQueue

DIGEST = "a" * 64
OTHER = "b" * 64
MODEL = "gemma4:e2b"


class Transport:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.chats = 0
        self.resident: str | None = None
        self.installed = DIGEST
        self.changed_after = False
        self.missing_after = False
        self.version_changed = False

    def __call__(
        self, url: str, payload: dict[str, Any] | None, timeout: float,
    ) -> dict[str, Any]:
        endpoint = url.rsplit("/", 1)[-1]
        self.calls.append(endpoint)
        if endpoint == "tags":
            digest: str | None = OTHER if self.changed_after and self.chats else self.installed
            return {"models": [{"name": MODEL, "digest": digest}]}
        if endpoint == "ps":
            digest = None if self.missing_after and self.chats else self.resident
            return {"models": [] if digest is None else [{"name": MODEL, "digest": digest}]}
        if endpoint == "version":
            return {"version": "0.2" if self.version_changed and self.chats else "0.1"}
        assert endpoint == "chat"
        assert payload is not None
        self.chats += 1
        self.resident = self.installed
        return {"model": MODEL, "message": {"content": "{}"}, "done": True}


def request(expected: str | None = None, *, require: bool = True) -> InferenceRequest:
    return InferenceRequest(
        MODEL, (Message("user", "private prompt"),),
        expected_model_digest=expected, require_model_identity=require,
    )


def test_identity_verified_and_journaled(tmp_path: Path) -> None:
    transport = Transport()
    journal = tmp_path / "journal.jsonl"
    queue = RequestQueue(ModelLifecycleManager(OllamaClient(transport=transport)), journal=journal)
    try:
        result = queue.submit(request("sha256:" + DIGEST.upper())).result(3)
        assert result.model_digest == DIGEST
        assert result.ollama_version == "0.1"
        assert transport.calls == ["tags", "ps", "version", "chat", "tags", "ps", "version"]
        record = queue.diagnostics.snapshot()["history"][0]
        assert record["model_digest"] == DIGEST
        assert record["ollama_version"] == "0.1"
        assert DIGEST in journal.read_text()
        assert "private prompt" not in journal.read_text()
    finally:
        queue.close()


def test_pre_dispatch_rejection_keeps_coordinator_healthy() -> None:
    transport = Transport()
    manager = ModelLifecycleManager(OllamaClient(transport=transport))
    queue = RequestQueue(manager)
    try:
        with pytest.raises(ModelIdentityRejected):
            queue.submit(request(OTHER)).result(3)
        transport.resident = OTHER
        with pytest.raises(ModelIdentityRejected):
            queue.submit(request(DIGEST)).result(3)
        assert transport.chats == 0
        assert not queue.halted
        assert manager.snapshot().state == LifecycleState.IDLE
        transport.resident = None
        assert queue.submit(request(DIGEST)).result(3).model_digest == DIGEST
    finally:
        queue.close()


@pytest.mark.parametrize("failure", ["changed_after", "missing_after", "version_changed"])
def test_post_dispatch_identity_failure_halts(failure: str) -> None:
    transport = Transport()
    setattr(transport, failure, True)
    manager = ModelLifecycleManager(OllamaClient(transport=transport))
    queue = RequestQueue(manager)
    try:
        with pytest.raises(ModelIdentityUnverified):
            queue.submit(request(DIGEST)).result(3)
        assert queue.halted
        assert manager.snapshot().state == LifecycleState.UNKNOWN
        with pytest.raises(CoordinatorUnavailable):
            queue.submit(request())
        assert transport.chats == 1
    finally:
        queue.close()


def test_optional_operator_pin_and_legacy_behavior() -> None:
    transport = Transport()
    legacy = OllamaClient(transport=transport)
    result = legacy.infer(request(require=False))
    assert result.model_digest is None
    assert transport.calls == ["chat"]
    pinned = OllamaClient(Configuration(expected_model_digest=DIGEST), transport)
    with pytest.raises(ModelIdentityRejected):
        pinned.infer(request(OTHER))
    assert pinned.infer(request(require=False)).model_digest == DIGEST
    with pytest.raises(ModelIdentityRejected):
        pinned.generate(MODEL, "test")
    with pytest.raises(InvalidRequest):
        request("a" * 12)
    with pytest.raises(ValueError):
        Configuration(expected_model_digest="bad")


def test_ipc_identity_contract() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))
        transport = Transport()
        engine = ModelLifecycleManager(OllamaClient(config, transport))
        queue = RequestQueue(engine)
        with _Server(config.state_dir / "coordinator.sock", queue, config, engine) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                client = CoordinatorClient(config)
                assert "model_identity" in client.status()["capabilities"]
                with pytest.raises(ModelIdentityRejected):
                    client.infer(request(OTHER))
                assert transport.chats == 0
                result = client.infer(request(DIGEST))
                assert result.model_digest == DIGEST
                assert result.ollama_version == "0.1"
                transport.changed_after = True
                transport.chats = 0
                with pytest.raises(ModelIdentityUnverified):
                    client.infer(request(DIGEST))
                assert queue.halted
                assert transport.chats == 1
            finally:
                server.shutdown()
                worker.join(5)
                queue.close()
