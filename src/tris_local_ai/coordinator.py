"""Local IPC coordinator. Only the service owns the inference engine."""
import argparse
import json
import math
import os
import signal
import socket
import socketserver
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol, cast

from .configuration import Configuration
from .engine import (
    CAPABILITIES,
    PROTOCOL_VERSION,
    SUPPORTED_OPTIONS,
    AIEngine,
    InferenceRequest,
    InferenceResponse,
    Message,
)
from .exceptions import InvalidRequest, LocalAIError
from .model_lifecycle import ModelLifecycleManager
from .ollama_client import OllamaClient
from .recovery import recover
from .request_queue import (
    CoordinatorUnavailable,
    QueueExpired,
    QueueFull,
    RequestQueue,
)
from .resource_manager import ResourceManager, sample_resources
from .shared_process_lock import SharedProcessLock, private_state_dir

_MAX_FRAME = 2 * 1024 * 1024


class _Readable(Protocol):
    def readline(self, size: int, /) -> bytes: ...


def _read(stream: _Readable) -> dict[str, Any]:
    raw = stream.readline(_MAX_FRAME + 1)
    if not raw or len(raw) > _MAX_FRAME or not raw.endswith(b"\n"):
        raise ValueError("Invalid IPC frame")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise TypeError("Expected object")
    return result


def _encode(data: dict[str, Any]) -> bytes:
    raw = json.dumps(data, allow_nan=False).encode() + b"\n"
    if len(raw) > _MAX_FRAME:
        raise ValueError("IPC frame too large")
    return raw


def _request(data: dict[str, Any]) -> InferenceRequest:
    if data.keys() - {"client", "model", "messages", "format", "options", "think",
                      "protocol_version"}:
        raise InvalidRequest("Unsupported request field")
    model, messages, output_format = data.get("model"), data.get("messages"), data.get("format")
    if not isinstance(model, str) or not isinstance(messages, list):
        raise TypeError("Invalid request")
    parsed: list[Message] = []
    for item in messages:
        if not isinstance(item, dict):
            raise TypeError("Invalid message")
        role, content = item.get("role"), item.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Invalid message")
        parsed.append(Message(role, content))
    if output_format is not None and output_format != "json" and not isinstance(output_format, dict):
        raise ValueError("Invalid output format")
    return InferenceRequest(
        model, tuple(parsed), output_format, data.get("options"), data.get("think")
    )


def _validate_policy(request: InferenceRequest, config: Configuration) -> None:
    if request.model != config.model:
        raise InvalidRequest("Model not permitted by coordinator")
    options = request.options or {}
    for key, limit in (
        ("num_ctx", config.max_context_tokens),
        ("num_predict", config.max_prediction_tokens),
    ):
        if key in options and options[key] > limit:
            raise InvalidRequest("Generation option exceeds coordinator ceiling")


def _contract(config: Configuration) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "capabilities": list(CAPABILITIES),
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "model": config.model,
        "max_context_tokens": config.max_context_tokens,
        "max_prediction_tokens": config.max_prediction_tokens,
    }


def _optional_string(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise LocalAIError("Invalid IPC response metadata")
    return value


def _optional_tokens(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise LocalAIError("Invalid IPC token count")
    return int(value)


def _optional_duration(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise LocalAIError("Invalid IPC duration")
    return float(value)


def _path(config: Configuration) -> Path:
    return config.state_dir / "coordinator.sock"


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = False
    block_on_close = True

    def __init__(
        self, path: Path, queue: RequestQueue, config: Configuration, engine: AIEngine
    ) -> None:
        self.queue = queue
        self.engine = engine
        self.config = config
        super().__init__(str(path), _Handler)


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server = cast(_Server, self.server)
        self.request.settimeout(5.0)
        submitted = False
        try:
            data = _read(self.rfile)
            negotiated = data.get("operation") == "negotiate"
            if negotiated:
                self.wfile.write(_encode({"ok": True, **_contract(server.config)}))
                data = _read(self.rfile)
            if data.get("operation") == "status":
                status = server.queue.diagnostics.snapshot()
                status.update(_contract(server.config))
                status["halted"] = server.queue.halted
                status["resources"] = asdict(sample_resources())
                if isinstance(server.engine, ModelLifecycleManager):
                    status["lifecycle"] = asdict(server.engine.snapshot())
                self.wfile.write(_encode({"ok": True, "status": status}))
                return
            client = data.get("client", "anonymous")
            if not isinstance(client, str) or not 1 <= len(client) <= 80:
                raise ValueError("Invalid client label")
            if (
                (data.get("options") is not None or data.get("think") is not None
                 or "protocol_version" in data)
                and (not negotiated or data.get("protocol_version") != PROTOCOL_VERSION)
            ):
                raise InvalidRequest("Extended contract requires negotiation")
            request = _request(data)
            if isinstance(server.engine, ModelLifecycleManager):
                _validate_policy(request, server.config)
            future = server.queue.submit(request, client)
            submitted = True
            # Wait for admission, not for execution: an active inference is never retried.
            from time import monotonic, sleep

            deadline = monotonic() + server.config.queue_timeout
            while not future.running() and not future.done():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    if future.cancel():
                        raise QueueExpired("Queue deadline expired")
                    break
                sleep(min(0.02, remaining))
            response = future.result()
            reply: dict[str, Any] = {
                "ok": True, "model": response.model, "content": response.content,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "done_reason": response.done_reason,
                "request_id": response.request_id,
                "queue_duration_ms": response.queue_duration_ms,
                "inference_duration_ms": response.inference_duration_ms,
            }
            encoded = _encode(reply)
        except (QueueFull, QueueExpired, CoordinatorUnavailable) as exc:
            encoded = _encode({"ok": False, "error": type(exc).__name__})
        except (TypeError, ValueError, UnicodeError):
            error = "InferenceFailed" if submitted else "InvalidRequest"
            encoded = _encode({"ok": False, "error": error})
        except Exception:  # noqa: BLE001 - IPC boundary must redact arbitrary engine errors.
            encoded = _encode({"ok": False, "error": "InferenceFailed"})
        try:
            self.wfile.write(encoded)
        except OSError:
            # The client disconnected; never replay an accepted inference.
            pass


class CoordinatorClient:
    def __init__(
        self, config: Configuration | None = None, client: str = "anonymous"
    ) -> None:
        self._config = config or Configuration.load()
        self._client = client

    def status(self) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(5.0)
            connection.connect(str(_path(self._config)))
            connection.sendall(_encode({"operation": "status"}))
            with connection.makefile("rb") as stream:
                reply = _read(stream)
        status = reply.get("status")
        if reply.get("ok") is not True or not isinstance(status, dict):
            raise LocalAIError("Status unavailable")
        return status

    def infer(
        self, request: InferenceRequest, *, require_response_metadata: bool = False
    ) -> InferenceResponse:
        data: dict[str, Any] = {
            "client": self._client,
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "format": request.format,
        }
        extended = (
            require_response_metadata or request.options is not None or request.think is not None
        )
        if extended:
            data["protocol_version"] = PROTOCOL_VERSION
            if request.options is not None:
                data["options"] = dict(request.options)
            if request.think is not None:
                data["think"] = request.think
        payload = _encode(data)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(
                    self._config.queue_timeout + self._config.request_timeout + 10
                )
                connection.connect(str(_path(self._config)))
                with connection.makefile("rb") as stream:
                    if extended:
                        connection.sendall(_encode({"operation": "negotiate"}))
                        contract = _read(stream)
                        capabilities = contract.get("capabilities")
                        if (
                            contract.get("ok") is not True
                            or contract.get("protocol_version") != PROTOCOL_VERSION
                            or not isinstance(capabilities, list)
                            or not all(item in capabilities for item in CAPABILITIES)
                        ):
                            raise InvalidRequest("Coordinator contract incompatible")
                    connection.sendall(payload)
                    reply = _read(stream)
        except InvalidRequest:
            raise
        except (OSError, TypeError, ValueError) as exc:
            raise CoordinatorUnavailable("IPC failed; inference outcome may be unknown") from exc
        if reply.get("ok") is not True:
            error = reply.get("error")
            if error == "InvalidRequest":
                raise InvalidRequest("Coordinator rejected request before dispatch")
            if error == "QueueFull":
                raise QueueFull("Inference queue is full")
            if error == "QueueExpired":
                raise QueueExpired("Queue deadline expired")
            if error == "CoordinatorUnavailable":
                raise CoordinatorUnavailable("Coordinator halted")
            raise LocalAIError("Coordinator rejected or failed inference")
        model, content = reply.get("model"), reply.get("content")
        if not isinstance(model, str) or not isinstance(content, str):
            raise LocalAIError("Invalid IPC response")
        if extended and (
            not {"done_reason", "request_id", "queue_duration_ms", "inference_duration_ms"}
            <= reply.keys()
            or not reply.get("request_id")
            or reply.get("queue_duration_ms") is None
            or reply.get("inference_duration_ms") is None
        ):
            raise LocalAIError("Missing negotiated response metadata; do not replay")
        return InferenceResponse(
            model, content, _optional_tokens(reply, "prompt_tokens"),
            _optional_tokens(reply, "completion_tokens"),
            _optional_string(reply, "done_reason"), _optional_string(reply, "request_id"),
            _optional_duration(reply, "queue_duration_ms"),
            _optional_duration(reply, "inference_duration_ms"),
        )


def serve(config: Configuration, engine: AIEngine | None = None) -> None:
    directory = private_state_dir(config.state_dir)
    with SharedProcessLock(directory):
        path = _path(config)
        marker = directory / "unclean-shutdown"
        if marker.exists():
            raise CoordinatorUnavailable(
                "Previous coordinator did not shut down cleanly; verify Ollama idle before recovery"
            )
        if path.exists() or path.is_symlink():
            if not path.is_socket():
                raise RuntimeError("Refusing to remove non-socket path")
            path.unlink()
        # Persist the crash marker before accepting requests.
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        managed_engine = (
            engine if engine is not None
            else ModelLifecycleManager(OllamaClient(config), config.model_keep_alive_seconds)
        )
        queue = RequestQueue(
            managed_engine,
            admission=ResourceManager(config).assess if engine is None else None,
            queue_timeout=config.queue_timeout,
            poll_seconds=config.resource_poll_seconds,
            journal=directory / "diagnostics.jsonl",
            journal_max_bytes=config.journal_max_bytes,
            journal_backups=config.journal_backups,
        )
        clean = False
        try:
            with _Server(path, queue, config, managed_engine) as server:
                path.chmod(0o600)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    queue.stop_accepting()
            clean = True
        finally:
            queue.close()
            path.unlink(missing_ok=True)
            if clean and not queue.halted:
                marker.unlink(missing_ok=True)


def _terminate(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local inference coordinator")
    parser.add_argument("command", choices=("serve", "status", "recover", "health"), nargs="?", default="serve")
    parser.add_argument("--confirm-ollama-idle", action="store_true")
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps(CoordinatorClient().status(), indent=2))
    elif args.command == "recover":
        print(json.dumps({"recovered": recover(
            Configuration.load(), confirmed_idle=args.confirm_ollama_idle
        )}))
    elif args.command == "health":
        status = CoordinatorClient().status()
        version = OllamaClient(Configuration.load()).version()
        healthy = not status["halted"] and not status["journal_error"]
        print(json.dumps({"healthy": healthy, "ollama_version": version}))
        raise SystemExit(0 if healthy else 1)
    else:
        signal.signal(signal.SIGTERM, _terminate)
        serve(Configuration.load())


if __name__ == "__main__":
    main()
