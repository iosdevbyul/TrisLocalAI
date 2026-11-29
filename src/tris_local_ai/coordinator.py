"""Local IPC coordinator. Only the service owns the inference engine."""
import argparse
import json
import math
import os
import select
import signal
import socket
import socketserver
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Protocol, cast
from uuid import uuid4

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
from .exceptions import ExecutionTimedOut, InvalidRequest, LocalAIError
from .model_identity import ModelIdentityRejected, ModelIdentityUnverified, normalize_digest
from .model_lifecycle import ModelLifecycleManager
from .ollama_client import OllamaClient
from .recovery import recover
from .request_queue import (
    CoordinatorUnavailable,
    QueueExpired,
    QueueFull,
    RequestQueue,
)
from .reservation import ComputeLease
from .resource_manager import ResourceManager, sample_resources
from .shared_process_lock import SharedProcessLock, private_state_dir

_MAX_FRAME = 2 * 1024 * 1024
_RESERVATION_CAPABILITY = "external_compute_reservation"
_LEASE_CAPABILITY = "compute_reservation_lease"
_EXECUTION_POLICY_CAPABILITY = "execution_policy"
_MODEL_IDENTITY_CAPABILITY = "model_identity"
_EXECUTION_TIMEOUT_CAPABILITY = "execution_timeout"
_local_guard = Lock()
_local_reservations: set[Path] = set()


def _after_fork() -> None:
    # Retain inherited reservation restrictions, but not a possibly locked mutex.
    global _local_guard
    _local_guard = Lock()


os.register_at_fork(after_in_child=_after_fork)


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
                      "protocol_version", "expected_execution_policy",
                      "expected_model_digest", "require_model_identity",
                      "execution_timeout_seconds"}:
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
        model, tuple(parsed), output_format, data.get("options"), data.get("think"),
        data.get("expected_model_digest"), data.get("require_model_identity", False),
        data.get("execution_timeout_seconds"),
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
        "capabilities": [
            *CAPABILITIES, _RESERVATION_CAPABILITY, _EXECUTION_POLICY_CAPABILITY,
            _MODEL_IDENTITY_CAPABILITY, _EXECUTION_TIMEOUT_CAPABILITY, "resource_telemetry",
            _LEASE_CAPABILITY,
        ],
        "telemetry_interval_seconds": config.telemetry_interval_seconds,
        "max_execution_timeout_seconds": min(config.request_timeout, 86400),
        "expected_model_digest": config.expected_model_digest,
        "execution_policy": config.execution_policy.options(),
        "reservation_max_seconds": config.reservation_max_seconds,
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "model": config.model,
        "max_context_tokens": config.max_context_tokens,
        "max_prediction_tokens": config.max_prediction_tokens,
    }


def _parse_compute_lease(
    grant: dict[str, Any], identifier: str, workload: str,
) -> ComputeLease:
    deadline = grant.get("deadline_monotonic")
    maximum = grant.get("max_seconds")
    try:
        if (
            not isinstance(deadline, (int, float)) or isinstance(deadline, bool)
            or not isinstance(maximum, (int, float)) or isinstance(maximum, bool)
        ):
            raise TypeError("Invalid reservation timing types")
        deadline = float(deadline)
        maximum = float(maximum)
        remaining = deadline - monotonic()
        if (
            not math.isfinite(deadline) or not math.isfinite(maximum)
            or not 0 < remaining <= maximum
        ):
            raise ValueError("Invalid reservation timing bounds")
    except (TypeError, ValueError, OverflowError) as exc:
        raise CoordinatorUnavailable("Expired or invalid reservation grant") from exc
    return ComputeLease(identifier, workload, maximum, deadline)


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
    def _reserve(self, server: _Server, data: dict[str, Any]) -> None:
        if data.keys() != {"operation", "protocol_version", "client", "workload"}:
            raise InvalidRequest("Invalid reservation request")
        client, workload = data["client"], data["workload"]
        if not isinstance(client, str) or not 1 <= len(client) <= 80:
            raise InvalidRequest("Invalid client label")
        if not isinstance(workload, str) or not 1 <= len(workload) <= 80:
            raise InvalidRequest("Invalid workload label")
        reservation = server.queue.reserve(client, workload)
        try:
            deadline = monotonic() + server.config.queue_timeout
            while not reservation.granted.done():
                remaining = deadline - monotonic()
                if remaining <= 0 and reservation.granted.cancel():
                    raise QueueExpired("Reservation queue deadline expired")
                if select.select([self.request], [], [], 0.02)[0]:
                    # A disconnected or prematurely speaking caller must not get a grant.
                    raise CoordinatorUnavailable("Reservation connection closed or invalid")
            reservation.granted.result()
            if reservation.remaining_seconds() <= 0:
                raise CoordinatorUnavailable("Reservation expired before delivery")
            release_token = uuid4().hex
            self.request.settimeout(reservation.remaining_seconds())
            self.wfile.write(_encode({
                "ok": True, "request_id": reservation.request_id,
                "max_seconds": reservation.max_seconds,
                "deadline_monotonic": reservation.deadline,
                "release_token": release_token,
            }))
            try:
                release = _read(self.rfile)
            except (OSError, TypeError, ValueError) as exc:
                raise CoordinatorUnavailable("External compute outcome unknown") from exc
            if release != {"operation": "release_compute", "release_token": release_token}:
                raise CoordinatorUnavailable("External compute outcome unknown")
            reservation.finish(released=True)
            reservation.completed.result()
            self.wfile.write(_encode({"ok": True, "released": True}))
        finally:
            if not reservation.granted.cancel():
                reservation.finish(released=False)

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
            if data.get("operation") == "reserve_compute":
                if not negotiated or data.get("protocol_version") != PROTOCOL_VERSION:
                    raise InvalidRequest("Reservation requires negotiation")
                self._reserve(server, data)
                return
            client = data.get("client", "anonymous")
            if not isinstance(client, str) or not 1 <= len(client) <= 80:
                raise ValueError("Invalid client label")
            if (
                (data.get("options") is not None or data.get("think") is not None
                 or "protocol_version" in data or "expected_execution_policy" in data
                 or "expected_model_digest" in data or "require_model_identity" in data
                 or "execution_timeout_seconds" in data)
                and (not negotiated or data.get("protocol_version") != PROTOCOL_VERSION)
            ):
                raise InvalidRequest("Extended contract requires negotiation")
            if "expected_execution_policy" in data:
                server.config.execution_policy.require(data["expected_execution_policy"])
            request = _request(data)
            if isinstance(server.engine, ModelLifecycleManager):
                _validate_policy(request, server.config)
            if (
                request.execution_timeout_seconds is not None
                and request.execution_timeout_seconds > server.config.request_timeout
            ):
                raise InvalidRequest("Execution timeout exceeds coordinator ceiling")
            future = server.queue.submit(request, client)
            submitted = True
            # Wait for admission, not for execution: an active inference is never retried.
            from time import sleep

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
                "model_digest": response.model_digest,
                "ollama_version": response.ollama_version,
                "provider_timings_ns": response.provider_timings_ns,
                "resource_telemetry": response.resource_telemetry,
            }
            encoded = _encode(reply)
        except (
            QueueFull, QueueExpired, CoordinatorUnavailable,
            ModelIdentityRejected, ModelIdentityUnverified, ExecutionTimedOut,
        ) as exc:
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

    @contextmanager
    def reserve_compute(self, workload: str) -> Iterator[str]:
        """Preserve the original reservation-ID contract."""
        with self._reserve_compute(workload, require_lease=False) as lease:
            yield lease.request_id

    @contextmanager
    def reserve_compute_lease(self, workload: str) -> Iterator[ComputeLease]:
        """Grant exclusive work with a server-issued monotonic deadline.

        Stop and join all workers before the deadline and normal context exit.
        A lease does not renew, cancel workers, or guarantee coordinator health.
        """
        with self._reserve_compute(workload, require_lease=True) as lease:
            yield lease

    @contextmanager
    def _reserve_compute(
        self, workload: str, *, require_lease: bool,
    ) -> Iterator[ComputeLease]:
        """Shared reservation negotiation, ownership and release implementation."""
        key = _path(self._config)
        owner = os.getpid()
        with _local_guard:
            if key in _local_reservations:
                raise InvalidRequest("Nested or concurrent reservation in this process")
            _local_reservations.add(key)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(self._config.queue_timeout + 10)
                try:
                    connection.connect(str(key))
                    connection.sendall(_encode({"operation": "negotiate"}))
                except OSError as exc:
                    raise CoordinatorUnavailable("Reservation connection failed") from exc
                with connection.makefile("rb") as stream:
                    try:
                        contract = _read(stream)
                        caps = contract.get("capabilities")
                        if (
                            contract.get("ok") is not True
                            or contract.get("protocol_version") != PROTOCOL_VERSION
                            or not isinstance(caps, list)
                            or _RESERVATION_CAPABILITY not in caps
                            or (require_lease and _LEASE_CAPABILITY not in caps)
                        ):
                            raise InvalidRequest("Coordinator lacks compute reservation")
                        connection.sendall(_encode({
                            "operation": "reserve_compute", "protocol_version": PROTOCOL_VERSION,
                            "client": self._client, "workload": workload,
                        }))
                        grant = _read(stream)
                    except InvalidRequest:
                        raise
                    except (OSError, TypeError, ValueError) as exc:
                        raise CoordinatorUnavailable("Reservation IPC outcome unknown") from exc
                    if grant.get("ok") is not True:
                        error = grant.get("error")
                        if error == "QueueFull":
                            raise QueueFull("Compute queue is full")
                        if error == "QueueExpired":
                            raise QueueExpired("Reservation queue deadline expired")
                        if error == "InvalidRequest":
                            raise InvalidRequest("Reservation rejected")
                        raise CoordinatorUnavailable("Reservation unavailable")
                    identifier = grant.get("request_id")
                    if not isinstance(identifier, str) or not identifier:
                        raise CoordinatorUnavailable("Invalid reservation grant")
                    release_token = grant.get("release_token")
                    if not isinstance(release_token, str) or not release_token:
                        raise CoordinatorUnavailable("Expired or invalid reservation grant")
                    lease = _parse_compute_lease(grant, identifier, workload)
                    # Shutdown explicitly on exceptional exit, even if a fork inherited
                    # the socket. Never let a forked child shut down the parent grant.
                    try:
                        yield lease
                    except BaseException:
                        if os.getpid() == owner:
                            try:
                                connection.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        raise
                    if os.getpid() != owner:
                        raise CoordinatorUnavailable("Forked process cannot release reservation")
                    try:
                        connection.settimeout(10)
                        connection.sendall(_encode({
                            "operation": "release_compute", "release_token": release_token,
                        }))
                        if _read(stream) != {"ok": True, "released": True}:
                            raise CoordinatorUnavailable("Reservation release not confirmed")
                    except (OSError, TypeError, ValueError) as exc:
                        raise CoordinatorUnavailable("Reservation release outcome unknown") from exc
        finally:
            if os.getpid() == owner:
                with _local_guard:
                    _local_reservations.discard(key)

    def infer(
        self, request: InferenceRequest, *, require_response_metadata: bool = False,
        expected_execution_policy: Mapping[str, int] | None = None,
    ) -> InferenceResponse:
        with _local_guard:
            if _path(self._config) in _local_reservations:
                raise InvalidRequest("Inference inside a local compute reservation is forbidden")
        data: dict[str, Any] = {
            "client": self._client,
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "format": request.format,
        }
        identity_required = request.require_model_identity or request.expected_model_digest is not None
        extended = (
            require_response_metadata or request.options is not None or request.think is not None
            or expected_execution_policy is not None or identity_required
            or request.execution_timeout_seconds is not None
        )
        if extended:
            data["protocol_version"] = PROTOCOL_VERSION
            if request.execution_timeout_seconds is not None:
                data["execution_timeout_seconds"] = request.execution_timeout_seconds
            if identity_required:
                data["require_model_identity"] = True
                if request.expected_model_digest is not None:
                    data["expected_model_digest"] = request.expected_model_digest
            if expected_execution_policy is not None:
                data["expected_execution_policy"] = dict(expected_execution_policy)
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
                            or (expected_execution_policy is not None
                                and _EXECUTION_POLICY_CAPABILITY not in capabilities)
                            or (identity_required and _MODEL_IDENTITY_CAPABILITY not in capabilities)
                            or (request.execution_timeout_seconds is not None
                                and _EXECUTION_TIMEOUT_CAPABILITY not in capabilities)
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
            if error == "ExecutionTimedOut":
                raise ExecutionTimedOut("Execution deadline elapsed; do not replay")
            if error == "ModelIdentityRejected":
                raise ModelIdentityRejected("Model identity rejected before dispatch")
            if error == "ModelIdentityUnverified":
                raise ModelIdentityUnverified("Dispatched result identity unverified; do not replay")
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
        digest = _optional_string(reply, "model_digest")
        version = _optional_string(reply, "ollama_version")
        if identity_required or digest is not None or version is not None:
            try:
                if (
                    digest is None or version is None or not version.strip()
                    or normalize_digest(digest) != digest
                    or (request.expected_model_digest is not None
                        and digest != request.expected_model_digest)
                    or model != request.model
                ):
                    raise ValueError("Incomplete or mismatched model identity")
            except ValueError as exc:
                raise ModelIdentityUnverified("Response identity unverified; do not replay") from exc
        timings = reply.get("provider_timings_ns")
        summary = reply.get("resource_telemetry")
        if timings is not None and (
            not isinstance(timings, dict)
            or any(type(v) is not int or v < 0 for v in timings.values())
        ):
            raise LocalAIError("Invalid provider timing metadata; do not replay")
        if summary is not None and (
            not isinstance(summary, dict) or summary.get("scope") != "host"
        ):
            raise LocalAIError("Invalid resource telemetry; do not replay")
        return InferenceResponse(
            model, content, _optional_tokens(reply, "prompt_tokens"),
            _optional_tokens(reply, "completion_tokens"),
            _optional_string(reply, "done_reason"), _optional_string(reply, "request_id"),
            _optional_duration(reply, "queue_duration_ms"),
            _optional_duration(reply, "inference_duration_ms"),
            digest, version, timings, summary,
        )


def serve(config: Configuration, engine: AIEngine | None = None) -> None:
    directory = private_state_dir(config.state_dir)
    with SharedProcessLock(directory):
        path = _path(config)
        marker = directory / "unclean-shutdown"
        external_marker = directory / "external-compute-active"
        if marker.exists() or external_marker.exists() or external_marker.is_symlink():
            raise CoordinatorUnavailable(
                "Previous coordinator did not shut down cleanly; verify all compute idle before recovery"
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
            reservation_max_seconds=config.reservation_max_seconds,
            reservation_marker=external_marker,
            max_execution_timeout_seconds=config.request_timeout,
            telemetry_sample=sample_resources if engine is None else None,
            telemetry_interval_seconds=config.telemetry_interval_seconds,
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
    parser.add_argument("--confirm-external-compute-idle", action="store_true")
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps(CoordinatorClient().status(), indent=2))
    elif args.command == "recover":
        print(json.dumps({"recovered": recover(
            Configuration.load(), confirmed_idle=args.confirm_ollama_idle,
            confirmed_external_idle=args.confirm_external_compute_idle,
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
