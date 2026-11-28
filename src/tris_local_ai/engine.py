"""Provider-neutral inference contract."""
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    model: str
    messages: tuple[Message, ...]
    format: Literal["json"] | dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.messages:
            raise ValueError("Model and messages are required")


@dataclass(frozen=True, slots=True)
class InferenceResponse:
    model: str
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class AIEngine(Protocol):
    def infer(self, request: InferenceRequest) -> InferenceResponse: ...
