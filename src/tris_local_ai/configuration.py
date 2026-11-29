"""Configuration shared by independent client processes."""
import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .execution_policy import ExecutionPolicy
from .model_identity import normalize_digest


def _state_dir() -> Path:
    return Path(os.environ.get(
        "TRIS_LOCAL_AI_STATE_DIR",
        str(Path.home() / ".local" / "state" / "tris-local-ai"),
    )).expanduser().resolve()


@dataclass(frozen=True, slots=True)
class Configuration:
    state_dir: Path = field(default_factory=_state_dir)
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "gemma4:e2b"
    max_parallel_requests: int = 1
    request_timeout: float = 300.0
    queue_timeout: float = 1800.0
    model_keep_alive_seconds: int = 300
    min_available_memory_bytes: int = 1073741824
    max_cpu_percent: float = 90.0
    max_swap_percent: float = 90.0
    resource_poll_seconds: float = 1.0
    macos_high_swap_min_available_bytes: int = 3 * 1024**3

    journal_max_bytes: int = 10 * 1024**2
    journal_backups: int = 3
    max_context_tokens: int = 8192
    max_prediction_tokens: int = 4096
    reservation_max_seconds: float = 3600.0
    ollama_num_thread: int | None = None
    ollama_num_gpu: int | None = None
    expected_model_digest: str | None = None
    telemetry_interval_seconds: float = 2.0

    @property
    def execution_policy(self) -> ExecutionPolicy:
        return ExecutionPolicy(self.ollama_num_thread, self.ollama_num_gpu)

    @classmethod
    def load(cls) -> "Configuration":
        directory = _state_dir()
        path = directory / "config.toml"
        if not path.exists():
            return cls(state_dir=directory)
        with path.open("rb") as stream:
            values = tomllib.load(stream)
        defaults = cls(state_dir=directory)
        allowed = {
            "model", "request_timeout", "queue_timeout", "model_keep_alive_seconds",
            "min_available_memory_bytes", "max_cpu_percent", "max_swap_percent",
            "resource_poll_seconds", "macos_high_swap_min_available_bytes",
            "journal_max_bytes", "journal_backups",
            "max_context_tokens", "max_prediction_tokens", "reservation_max_seconds",
            "ollama_num_thread", "ollama_num_gpu", "expected_model_digest",
            "telemetry_interval_seconds",
        }
        for key, value in values.items():
            if key not in allowed:
                raise ValueError(f"Unknown configuration key: {key}")
            default = getattr(defaults, key)
            valid = type(value) is type(default) or (
                type(default) is float and type(value) is int
            )
            if key in ("ollama_num_thread", "ollama_num_gpu"):
                valid = type(value) is int
            if key == "expected_model_digest":
                valid = type(value) is str
            if not valid or (type(value) is float and not math.isfinite(value)):
                raise ValueError(f"Invalid configuration value: {key}")
        return cls(state_dir=directory, **values)

    def __post_init__(self) -> None:
        ExecutionPolicy(self.ollama_num_thread, self.ollama_num_gpu)
        if (
            type(self.telemetry_interval_seconds) not in (int, float)
            or not 0 <= self.telemetry_interval_seconds <= 3600
            or 0 < self.telemetry_interval_seconds < 0.5
        ):
            raise ValueError("Invalid telemetry interval")
        if self.expected_model_digest is not None:
            object.__setattr__(self, "expected_model_digest",
                               normalize_digest(self.expected_model_digest))
        if (
            type(self.reservation_max_seconds) not in (int, float)
            or not math.isfinite(self.reservation_max_seconds)
            or self.reservation_max_seconds <= 0
        ):
            raise ValueError("Invalid reservation duration")
        if any(
            type(value) is not int or value < 1
            for value in (self.max_context_tokens, self.max_prediction_tokens)
        ):
            raise ValueError("Invalid generation ceilings")
        if self.journal_max_bytes < 1024 or not 1 <= self.journal_backups <= 20:
            raise ValueError("Invalid journal retention limits")
        if self.max_parallel_requests != 1:
            raise ValueError("Only serialized inference is supported initially")
        if self.model_keep_alive_seconds < 1:
            raise ValueError("Model keep-alive must be positive")
        if self.min_available_memory_bytes < 0 or self.resource_poll_seconds <= 0:
            raise ValueError("Invalid resource limits")
        if self.macos_high_swap_min_available_bytes < 0:
            raise ValueError("Invalid macOS high-swap memory threshold")
        if not 0 < self.max_cpu_percent <= 100 or not 0 < self.max_swap_percent <= 100:
            raise ValueError("Invalid resource percentage")
        if not self.model.strip():
            raise ValueError("Model cannot be empty")
        if (
            not math.isfinite(self.request_timeout) or not math.isfinite(self.queue_timeout)
            or self.request_timeout <= 0 or self.queue_timeout <= 0
        ):
            raise ValueError("Timeouts must be positive")
        object.__setattr__(self, "state_dir", self.state_dir.expanduser().resolve())
