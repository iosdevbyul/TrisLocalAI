"""Coordinator-owned retention policy, using Ollama's idle expiration."""
from dataclasses import dataclass
from enum import Enum
from threading import Lock

from .engine import InferenceRequest, InferenceResponse
from .model_identity import ModelIdentityRejected
from .ollama_client import OllamaClient
from .request_queue import CoordinatorUnavailable


class LifecycleState(str, Enum):
    IDLE = "idle"
    INFERRING = "inferring"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class LifecycleSnapshot:
    state: LifecycleState
    active_model: str | None
    last_completed_model: str | None


class ModelLifecycleManager:
    """Own inference retention; never send an explicit unload while work may exist."""

    def __init__(self, client: OllamaClient, keep_alive_seconds: int = 300) -> None:
        if keep_alive_seconds < 1:
            raise ValueError("Model keep-alive must be positive")
        self._client = client
        self._keep_alive = keep_alive_seconds
        self._lock = Lock()
        self._state = LifecycleState.IDLE
        self._active: str | None = None
        self._last_completed: str | None = None

    def snapshot(self) -> LifecycleSnapshot:
        with self._lock:
            return LifecycleSnapshot(self._state, self._active, self._last_completed)

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        with self._lock:
            if self._state != LifecycleState.IDLE:
                raise CoordinatorUnavailable("Lifecycle is busy or outcome unknown")
            self._state = LifecycleState.INFERRING
            self._active = request.model
        try:
            response = self._client._infer(request, self._keep_alive)
        except ModelIdentityRejected:
            with self._lock:
                self._state = LifecycleState.IDLE
                self._active = None
            raise
        except Exception:
            with self._lock:
                self._state = LifecycleState.UNKNOWN
            raise
        with self._lock:
            self._last_completed = response.model
            self._active = None
            self._state = LifecycleState.IDLE
        return response

    def loaded_models(self) -> tuple[str, ...]:
        """Authoritative residency snapshot; last completed model is not residency."""
        return self._client.loaded_models()
