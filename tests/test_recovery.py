import json
from pathlib import Path

import pytest

from tris_local_ai.configuration import Configuration
from tris_local_ai.diagnostics import Diagnostics
from tris_local_ai.recovery import recover
from tris_local_ai.shared_process_lock import CoordinatorAlreadyRunning, SharedProcessLock


def test_recovery_requires_confirmation_and_lock(tmp_path: Path) -> None:
    directory = tmp_path / "state"
    config = Configuration(state_dir=directory)
    directory.mkdir(mode=0o700)
    marker = directory / "unclean-shutdown"
    marker.touch()
    with pytest.raises(ValueError):
        recover(config, confirmed_idle=False)
    with SharedProcessLock(directory), pytest.raises(CoordinatorAlreadyRunning):
        recover(config, confirmed_idle=True)
    assert marker.exists()
    assert recover(config, confirmed_idle=True)
    assert not marker.exists()
    assert not recover(config, confirmed_idle=True)


def test_journal_survives_new_diagnostics(tmp_path: Path) -> None:
    journal = tmp_path / "diagnostics.jsonl"
    for _ in range(2):
        diagnostics = Diagnostics(journal=journal)
        identifier = diagnostics.submitted("research", "test")
        diagnostics.state(identifier, "running")
        diagnostics.finished(identifier, "completed")
        assert not diagnostics.snapshot()["journal_error"]
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(records) == 2
    assert all(record["state"] == "completed" for record in records)
    assert records[0]["request_id"] != records[1]["request_id"]


def test_journal_error_is_visible(tmp_path: Path) -> None:
    diagnostics = Diagnostics(journal=tmp_path / "missing" / "journal")
    identifier = diagnostics.submitted("research", "test")
    diagnostics.finished(identifier, "completed")
    assert diagnostics.snapshot()["journal_error"]
