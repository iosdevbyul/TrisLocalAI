from pathlib import Path

import pytest

from tris_local_ai import Configuration


def test_defaults() -> None:
    config = Configuration()
    assert config.max_parallel_requests == 1
    assert config.model == "gemma4:e2b"
    assert config.state_dir.is_absolute()


def test_shared_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRIS_LOCAL_AI_STATE_DIR", str(tmp_path))
    assert Configuration().state_dir == tmp_path.resolve()


def test_parallel_rejected() -> None:
    with pytest.raises(ValueError):
        Configuration(max_parallel_requests=2)


def test_invalid_timeout() -> None:
    with pytest.raises(ValueError):
        Configuration(queue_timeout=0)
