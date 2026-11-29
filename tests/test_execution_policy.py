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
    OllamaClient,
)
from tris_local_ai.coordinator import CoordinatorClient, _Server
from tris_local_ai.model_lifecycle import ModelLifecycleManager
from tris_local_ai.request_queue import RequestQueue


def test_operator_config_is_optional_and_validated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("TRIS_LOCAL_AI_STATE_DIR", str(tmp_path))
    assert Configuration.load().execution_policy.options() == {}
    path = tmp_path / "config.toml"
    path.write_text("ollama_num_thread = 4\nollama_num_gpu = 0\n")
    assert Configuration.load().execution_policy.options() == {"num_thread": 4, "num_gpu": 0}
    for content in ("ollama_num_thread = 0", "ollama_num_gpu = -1", "ollama_num_gpu = true"):
        path.write_text(content)
        with pytest.raises(ValueError):
            Configuration.load()


def test_request_cannot_override_runner_policy() -> None:
    for key in ("num_thread", "num_gpu"):
        with pytest.raises(InvalidRequest):
            InferenceRequest("test", (Message("user", "hello"),), options={key: 1})


def test_policy_forwarded_and_expectations_rejected_before_enqueue() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(
            state_dir=Path(directory), ollama_num_thread=4, ollama_num_gpu=0,
        )
        calls: list[dict[str, Any]] = []

        def transport(
            url: str, payload: dict[str, Any] | None, timeout: float,
        ) -> dict[str, Any]:
            assert payload is not None
            calls.append(payload)
            return {"model": config.model, "message": {"content": "ok"}, "done": True}

        engine = ModelLifecycleManager(OllamaClient(config, transport))
        queue = RequestQueue(engine)
        with _Server(config.state_dir / "coordinator.sock", queue, config, engine) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                client = CoordinatorClient(config)
                request = InferenceRequest(
                    config.model, (Message("user", "hello"),), options={"seed": 42},
                )
                for expected in ({"num_thread": 8}, {"num_gpu": 1}, {"num_gpu": False}):
                    with pytest.raises(InvalidRequest):
                        client.infer(request, expected_execution_policy=expected)
                assert not calls
                assert not queue.diagnostics.snapshot()["history"]
                assert not queue.halted
                assert client.status()["execution_policy"] == {"num_thread": 4, "num_gpu": 0}
                result = client.infer(
                    request, expected_execution_policy={"num_thread": 4, "num_gpu": 0},
                )
                assert result.content == "ok"
                assert calls[0]["options"] == {"seed": 42, "num_thread": 4, "num_gpu": 0}
                assert calls[0]["keep_alive"] == 300
                legacy = InferenceRequest(config.model, request.messages)
                assert client.infer(legacy).content == "ok"
                assert calls[1]["options"] == {"num_thread": 4, "num_gpu": 0}
            finally:
                server.shutdown()
                worker.join(5)
                queue.close()


def test_unconfigured_policy_is_not_claimed() -> None:
    with pytest.raises(InvalidRequest):
        Configuration().execution_policy.require({"num_gpu": 0})
