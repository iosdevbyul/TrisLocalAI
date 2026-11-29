"""Provider-neutral inference contract."""
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol

from .exceptions import InvalidRequest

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
            if key == "seed" and not 0 <= value <= 2**31 - 1:
                raise InvalidRequest("Seed outside supported range")
            if key in ("num_ctx", "num_predict") and value <= 0:
                raise InvalidRequest("Token limits must be positive")
            if key == "top_k" and value < 0:
                raise InvalidRequest("Negative top_k")
        else:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise InvalidRequest("Expected finite numeric generation option")
            if value < 0 or (key == "top_p" and value > 1):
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
    think: bool | Literal["low", "medium", "high"] | None = None

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.messages:
            raise InvalidRequest("Model and messages are required")
        if self.options is not None:
            object.__setattr__(self, "options", _options(self.options))
        if (
            self.think is not None
            and type(self.think) is not bool
            and self.think not in ("low", "medium", "high")
        ):
            raise InvalidRequest("Unsupported think value")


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


class AIEngine(Protocol):
    def infer(self, request: InferenceRequest) -> InferenceResponse: ...
