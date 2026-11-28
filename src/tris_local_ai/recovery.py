"""Explicit operator recovery; never replay an uncertain inference."""
from pathlib import Path

from .configuration import Configuration
from .shared_process_lock import SharedProcessLock, private_state_dir


def recover(config: Configuration, *, confirmed_idle: bool) -> bool:
    if not confirmed_idle:
        raise ValueError("Verify Ollama is idle before acknowledging recovery")
    directory = private_state_dir(config.state_dir)
    with SharedProcessLock(directory):
        marker = directory / "unclean-shutdown"
        if not marker.exists():
            return False
        socket_path = directory / "coordinator.sock"
        if socket_path.exists() or socket_path.is_symlink():
            if not socket_path.is_socket() or socket_path.is_symlink():
                raise RuntimeError("Unsafe coordinator socket path")
            socket_path.unlink()
        marker.unlink()
        return True


def marker_path(config: Configuration) -> Path:
    return config.state_dir / "unclean-shutdown"
