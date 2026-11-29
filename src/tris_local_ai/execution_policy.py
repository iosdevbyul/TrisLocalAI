"""Operator-owned Ollama runner configuration, not an OS resource limiter."""
from collections.abc import Mapping
from dataclasses import dataclass

from .exceptions import InvalidRequest


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    num_thread: int | None = None
    num_gpu: int | None = None

    def __post_init__(self) -> None:
        for value, minimum in ((self.num_thread, 1), (self.num_gpu, 0)):
            if value is not None and (type(value) is not int or not minimum <= value <= 2**31 - 1):
                raise ValueError("Invalid Ollama execution policy")

    def options(self) -> dict[str, int]:
        result: dict[str, int] = {}
        if self.num_thread is not None:
            result["num_thread"] = self.num_thread
        if self.num_gpu is not None:
            result["num_gpu"] = self.num_gpu
        return result

    def require(self, expected: Mapping[str, int]) -> None:
        if not isinstance(expected, Mapping):
            raise InvalidRequest("Invalid execution policy expectation")
        configured = self.options()
        for key, value in expected.items():
            if type(value) is not int or key not in configured or configured[key] != value:
                raise InvalidRequest("Requested execution policy does not match coordinator")
