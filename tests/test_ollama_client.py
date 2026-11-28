from typing import Any

import pytest

from tris_local_ai import Configuration, InferenceRequest, Message, OllamaClient
from tris_local_ai.exceptions import ProtocolError, TransportError


def test_chat_schema_and_usage() -> None:
    schema = {"type": "object"}

    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        assert url == "http://127.0.0.1:11434/api/chat"
        assert timeout == 42
        assert payload == {
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "format": schema,
        }
        return {
            "model": "test", "message": {"content": "{}"}, "done": True,
            "prompt_eval_count": 3, "eval_count": 2,
        }

    client = OllamaClient(Configuration(request_timeout=42), transport)
    result = client.infer(InferenceRequest("test", (Message("user", "hello"),), schema))
    assert result.content == "{}"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 2


def test_version_and_models() -> None:
    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        assert payload is None
        if url.endswith("/version"):
            return {"version": "test"}
        if url.endswith("/tags"):
            return {"models": [{"name": "a"}, {"name": "b"}]}
        assert url.endswith("/ps")
        return {"models": [{"name": "b"}]}

    client = OllamaClient(transport=transport)
    assert client.version() == "test"
    assert client.available_models() == ("a", "b")
    assert client.loaded_models() == ("b",)


def test_generate() -> None:
    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        assert url.endswith("/api/generate")
        assert payload == {"model": "a", "prompt": "hello", "stream": False}
        return {"model": "a", "response": "world", "done": True}

    assert OllamaClient(transport=transport).generate("a", "hello").content == "world"


def test_incomplete_rejected() -> None:
    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        return {"model": "a", "response": "partial", "done": False}

    with pytest.raises(ProtocolError):
        OllamaClient(transport=transport).generate("a", "hello")


def test_no_implicit_retry() -> None:
    calls = 0

    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise TransportError("unknown outcome")

    with pytest.raises(TransportError):
        OllamaClient(transport=transport).generate("a", "hello")
    assert calls == 1
