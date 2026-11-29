"""Synchronous Ollama adapter; not a shared coordinator."""
import json
from typing import Any, Protocol
from urllib.error import HTTPError as UrlHTTPError
from urllib.error import URLError
from urllib.request import Request, urlopen

from .configuration import Configuration
from .engine import InferenceRequest, InferenceResponse
from .exceptions import HTTPError, ProtocolError, TransportError


class Transport(Protocol):
    def __call__(
        self, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]: ...


def http_transport(
    url: str, payload: dict[str, Any] | None, timeout: float
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except UrlHTTPError as exc:
        raise HTTPError(exc.code) from exc
    except (URLError, OSError) as exc:
        raise TransportError("Ollama transport failed; outcome may be unknown") from exc
    try:
        result = json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise ProtocolError("Invalid JSON response") from exc
    if not isinstance(result, dict):
        raise ProtocolError("Expected JSON object")
    return result


def _string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ProtocolError(f"Missing or invalid {key}")
    return value


def _tokens(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ProtocolError(f"Invalid {key}")
    return int(value)


class OllamaClient:
    def __init__(
        self, config: Configuration | None = None, transport: Transport = http_transport
    ) -> None:
        self._config = config or Configuration()
        self._transport = transport

    def _call(
        self, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        result = self._transport(
            self._config.ollama_url.rstrip("/") + path,
            payload,
            self._config.request_timeout,
        )
        if "error" in result:
            raise ProtocolError("Ollama returned an error")
        return result

    def version(self) -> str:
        return _string(self._call("/api/version"), "version")

    def _models(self, path: str) -> tuple[str, ...]:
        models = self._call(path).get("models")
        if not isinstance(models, list):
            raise ProtocolError("Missing models list")
        names = []
        for model in models:
            if not isinstance(model, dict):
                raise ProtocolError("Invalid model entry")
            names.append(_string(model, "name"))
        return tuple(names)

    def available_models(self) -> tuple[str, ...]:
        return self._models("/api/tags")

    def loaded_models(self) -> tuple[str, ...]:
        return self._models("/api/ps")

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        return self._infer(request, None)

    def _infer(
        self, request: InferenceRequest, keep_alive: int | None
    ) -> InferenceResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "stream": False,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if request.format is not None:
            payload["format"] = request.format
        options = dict(request.options or {})
        options.update(self._config.execution_policy.options())
        if options or request.options is not None:
            payload["options"] = options
        if request.think is not None:
            payload["think"] = request.think
        result = self._call("/api/chat", payload)
        message = result.get("message")
        if not isinstance(message, dict):
            raise ProtocolError("Missing chat message")
        return self._response(result, _string(message, "content"))

    def generate(
        self, model: str, prompt: str,
        format: dict[str, Any] | None = None,
    ) -> InferenceResponse:
        if not model.strip() or not prompt.strip():
            raise ValueError("Model and prompt are required")
        payload: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False}
        if format is not None:
            payload["format"] = format
        if policy := self._config.execution_policy.options():
            payload["options"] = policy
        result = self._call("/api/generate", payload)
        return self._response(result, _string(result, "response"))

    @staticmethod
    def _response(result: dict[str, Any], content: str) -> InferenceResponse:
        if result.get("done") is not True:
            raise ProtocolError("Incomplete inference response")
        done_reason = result.get("done_reason")
        if done_reason is not None and not isinstance(done_reason, str):
            raise ProtocolError("Invalid done_reason")
        return InferenceResponse(
            model=_string(result, "model"),
            content=content,
            prompt_tokens=_tokens(result, "prompt_eval_count"),
            completion_tokens=_tokens(result, "eval_count"),
            done_reason=done_reason,
        )
