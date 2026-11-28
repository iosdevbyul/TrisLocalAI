import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tris_local_ai import InferenceRequest, Message, OllamaClient
from tris_local_ai.exceptions import TransportError
from tris_local_ai.model_lifecycle import LifecycleState, ModelLifecycleManager
from tris_local_ai.request_queue import CoordinatorUnavailable


def request() -> InferenceRequest:
    return InferenceRequest("test", (Message("user", "hello"),))


def test_retention_and_residency() -> None:
    calls: list[dict[str, Any]] = []

    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        if url.endswith("/ps"):
            return {"models": []}
        assert payload is not None
        calls.append(payload)
        return {"model": "test", "message": {"content": "ok"}, "done": True}

    manager = ModelLifecycleManager(OllamaClient(transport=transport), 120)
    for _ in range(2):
        assert manager.infer(request()).content == "ok"
    assert [call["keep_alive"] for call in calls] == [120, 120]
    assert manager.snapshot().state == LifecycleState.IDLE
    assert manager.snapshot().last_completed_model == "test"
    assert manager.loaded_models() == ()


def test_unknown_outcome_blocks_lifecycle() -> None:
    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        raise TransportError("unknown")

    manager = ModelLifecycleManager(OllamaClient(transport=transport))
    with pytest.raises(TransportError):
        manager.infer(request())
    assert manager.snapshot().state == LifecycleState.UNKNOWN
    with pytest.raises(CoordinatorUnavailable):
        manager.infer(request())


def test_active_inference_excludes_second() -> None:
    started = threading.Event()
    release = threading.Event()

    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        started.set()
        if not release.wait(5):
            raise RuntimeError("test timeout")
        return {"model": "test", "message": {"content": "ok"}, "done": True}

    manager = ModelLifecycleManager(OllamaClient(transport=transport))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(manager.infer, request())
        try:
            assert started.wait(3)
            assert manager.snapshot().state == LifecycleState.INFERRING
            with pytest.raises(CoordinatorUnavailable):
                manager.infer(request())
        finally:
            release.set()
        assert future.result(3).content == "ok"
    assert manager.snapshot().active_model is None
