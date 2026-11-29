import json
from pathlib import Path

import pytest

from tris_local_ai.configuration import Configuration
from tris_local_ai.diagnostics import Diagnostics


def test_shared_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRIS_LOCAL_AI_STATE_DIR", str(tmp_path))
    assert Configuration.load().model == "gemma4:e2b"
    (tmp_path / "config.toml").write_text(
        'model = "test"\nqueue_timeout = 600\njournal_backups = 2\n'
    )
    config = Configuration.load()
    assert config.model == "test"
    assert config.queue_timeout == 600
    assert config.journal_backups == 2


@pytest.mark.parametrize("content", [
    "queue_timeout = nan", "queue_timeout = true",
    "max_parallel_requests = 2", "journal_backups = 0",
    "unknown = 1",
])
def test_invalid_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str,
) -> None:
    monkeypatch.setenv("TRIS_LOCAL_AI_STATE_DIR", str(tmp_path))
    (tmp_path / "config.toml").write_text(content)
    with pytest.raises(ValueError):
        Configuration.load()


def test_journal_retention(tmp_path: Path) -> None:
    journal = tmp_path / "diagnostics.jsonl"
    diagnostics = Diagnostics(journal=journal, max_bytes=1024, backups=2)
    identifiers = []
    for _ in range(20):
        identifier = diagnostics.submitted("client", "model")
        identifiers.append(identifier)
        diagnostics.finished(identifier, "completed")
    assert not diagnostics.snapshot()["journal_error"]
    paths = list(tmp_path.glob("diagnostics.jsonl*"))
    assert len(paths) == 3
    assert all(path.stat().st_size <= 1024 for path in paths)
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert records[-1]["request_id"] == identifiers[-1]
