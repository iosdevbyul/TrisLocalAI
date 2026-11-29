"""Provider-neutral inference contract."""
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol

from .exceptions import InvalidRequest
from .model_identity import normalize_digest

OptionValue = int | float
SUPPORTED_OPTIONS = frozenset({
    "temperature", "seed", "num_ctx", "num_predict", "top_p", "top_k", "repeat_penalty",
})
PROTOCOL_VERSION = 2
CAPABILITIES = ("options", "think", "response_metadata")


def _options(values: Mapping[str, OptionValue]) -> Mapping[str, OptionValue]:
    if not isinstance(values, Mapping):
        raise InvalidRequest("Options must be an object")
    copied = dict(values)
    for key, value in copied.items():
        if key not in SUPPORTED_OPTIONS:
            raise InvalidRequest("Unsupported generation option")
        if key in ("seed", "num_ctx", "num_predict", "top_k"):
            if type(value) is not int:
                raise InvalidRequest("Expected integer generation option")
            if not 0 <= value <= 2**31 - 1:
                raise InvalidRequest("Integer generation option outside supported range")
            if key in ("num_ctx", "num_predict") and value <= 0:
                raise InvalidRequest("Token limits must be positive")
        else:
            if type(value) not in (int, float) or abs(value) > 3.402823466e38:
                raise InvalidRequest("Expected finite numeric generation option")
            if not math.isfinite(value) or value < 0 or (key == "top_p" and value > 1):
                raise InvalidRequest("Generation option outside supported range")
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    model: str
    messages: tuple[Message, ...]
    format: Literal["json"] | dict[str, Any] | None = None

    options: Mapping[str, OptionValue] | None = None
    think: bool | None = None
    expected_model_digest: str | None = None
    require_model_identity: bool = False
    execution_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.messages:
            raise InvalidRequest("Model and messages are required")
        if self.options is not None:
            object.__setattr__(self, "options", _options(self.options))
        if self.think is not None and type(self.think) is not bool:
            raise InvalidRequest("Unsupported think value")
        timeout = self.execution_timeout_seconds
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 < timeout <= 86400
        ):
            raise InvalidRequest("Invalid execution timeout")
        if type(self.require_model_identity) is not bool:
            raise InvalidRequest("Invalid model identity requirement")
        if self.expected_model_digest is not None:
            try:
                digest = normalize_digest(self.expected_model_digest)
            except (TypeError, ValueError) as exc:
                raise InvalidRequest("Invalid expected model digest") from exc
            object.__setattr__(self, "expected_model_digest", digest)


@dataclass(frozen=True, slots=True)
class InferenceResponse:
    model: str
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    done_reason: str | None = None
    request_id: str | None = None
    queue_duration_ms: float | None = None
    inference_duration_ms: float | None = None
    model_digest: str | None = None
    ollama_version: str | None = None
    provider_timings_ns: dict[str, int] | None = None
    resource_telemetry: dict[str, Any] | None = None


class AIEngine(Protocol):
    def infer(self, request: InferenceRequest) -> InferenceResponse: ...
