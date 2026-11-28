"""Configuration shared by independent client processes."""
import os
from dataclasses import dataclass, field
from pathlib import Path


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

    def __post_init__(self) -> None:
        if self.max_parallel_requests != 1:
            raise ValueError("Only serialized inference is supported initially")
        if self.model_keep_alive_seconds < 1:
            raise ValueError("Model keep-alive must be positive")
        if not self.model.strip():
            raise ValueError("Model cannot be empty")
        if self.request_timeout <= 0 or self.queue_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        object.__setattr__(self, "state_dir", self.state_dir.expanduser().resolve())
