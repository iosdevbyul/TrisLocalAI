import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from tris_local_ai import (
    Configuration,
    InferenceRequest,
    InvalidRequest,
    Message,
    OllamaClient,
)
from tris_local_ai.coordinator import (
    CoordinatorClient,
    _encode,
    _read,
    _request,
    _Server,
    _validate_policy,
)
from tris_local_ai.model_lifecycle import ModelLifecycleManager
from tris_local_ai.request_queue import RequestQueue


def test_contract_preserves_options_and_false() -> None:
    options = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1536}
    request = InferenceRequest(
        "gemma4:e2b", (Message("user", "hello"),), options=options, think=False
    )
    options["seed"] = 7

    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        assert payload is not None
        assert payload["options"]["seed"] == 42
        assert payload["think"] is False
        return {
            "model": request.model, "message": {"content": "{}"},
            "done": True, "done_reason": "length",
        }

    queue = RequestQueue(OllamaClient(transport=transport))
    try:
        response = queue.submit(request, "research").result(3)
        assert response.done_reason == "length"
        record = queue.diagnostics.snapshot()["history"][0]
        assert response.request_id == record["request_id"]
        assert record["done_reason"] == "length"
        assert response.queue_duration_ms is not None
        assert response.inference_duration_ms is not None
    finally:
        queue.close()


@pytest.mark.parametrize("options", [
    {"num_ctx": True}, {"num_predict": -1}, {"temperature": float("nan")},
    {"top_p": 1.1}, {"keep_alive": 0}, {"num_gpu": 99},
])
def test_invalid_options(options: dict[str, Any]) -> None:
    with pytest.raises(InvalidRequest):
        InferenceRequest("test", (Message("user", "hello"),), options=options)


def test_server_policy(tmp_path: Path) -> None:
    config = Configuration(state_dir=tmp_path)
    request = _request({
        "model": config.model, "messages": [{"role": "user", "content": "hello"}],
        "options": {"num_ctx": 8193}, "think": False,
    })
    with pytest.raises(InvalidRequest):
        _validate_policy(request, config)
    with pytest.raises(InvalidRequest):
        _validate_policy(InferenceRequest("other", request.messages), config)


def test_ipc_contract(tmp_path: Path) -> None:
    import tempfile

    calls: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))

        def transport(
            url: str, payload: dict[str, Any] | None, timeout: float
        ) -> dict[str, Any]:
            assert payload is not None
            calls.append(payload)
            return {
                "model": config.model, "message": {"content": "{}"},
                "done": True, "done_reason": "length",
            }

        engine = ModelLifecycleManager(OllamaClient(config, transport))
        queue = RequestQueue(engine)
        path = config.state_dir / "coordinator.sock"
        with _Server(path, queue, config, engine) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                client = CoordinatorClient(config)
                messages = (Message("user", "hello"),)
                for seed in (42, 99):
                    result = client.infer(InferenceRequest(
                        config.model, messages, options={"seed": seed}, think=False,
                    ))
                    assert result.done_reason == "length"
                    assert result.request_id is not None
                assert [call["options"]["seed"] for call in calls] == [42, 99]
                assert all(call["think"] is False for call in calls)
                assert all(call["keep_alive"] == 300 for call in calls)
                with pytest.raises(InvalidRequest):
                    client.infer(InferenceRequest(
                        config.model, messages, options={"num_ctx": 8193},
                    ))
                assert len(calls) == 2
                # Legacy wire request still works with the upgraded server.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    connection.settimeout(3)
                    connection.connect(str(path))
                    connection.sendall(_encode({
                        "model": config.model,
                        "messages": [{"role": "user", "content": "legacy"}],
                    }))
                    with connection.makefile("rb") as stream:
                        assert _read(stream)["ok"] is True
                assert "options" not in calls[-1]
                assert "think" not in calls[-1]
                result = client.infer(
                    InferenceRequest(config.model, messages), require_response_metadata=True,
                )
                assert result.done_reason == "length"
                assert result.request_id is not None
            finally:
                server.shutdown()
                worker.join()
                queue.close()


@pytest.mark.parametrize("metadata_only", [False, True])
def test_old_server_rejects_negotiation_without_dispatch(metadata_only: bool) -> None:
    import tempfile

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
                    connection.sendall(_encode({"ok": False, "error": "InvalidRequest"}))
                    assert connection.recv(1) == b""

            worker = threading.Thread(target=legacy)
            worker.start()
            try:
                with pytest.raises(InvalidRequest):
                    CoordinatorClient(config).infer(InferenceRequest(
                        config.model, (Message("user", "hello"),),
                        think=None if metadata_only else False,
                    ), require_response_metadata=metadata_only)
            finally:
                worker.join(5)
            assert received == [{"operation": "negotiate"}]


def test_unknown_fields_and_named_thinking_rejected() -> None:
    data: dict[str, Any] = {
        "model": "test", "messages": [{"role": "user", "content": "hello"}],
    }
    with pytest.raises(InvalidRequest):
        _request({**data, "keep_alive": 0})
    with pytest.raises(InvalidRequest):
        _request({**data, "think": "high"})
    with pytest.raises(InvalidRequest):
        _request({**data, "options": {"temperature": 10**1000}})
    with pytest.raises(InvalidRequest):
        _request({**data, "options": {"top_k": 2**31}})
