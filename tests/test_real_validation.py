from typing import Any

from tris_local_ai.validate_multi_process import evaluate


def record(label: str, submitted: float, started: float, finished: float) -> dict[str, Any]:
    return {
        "client": label, "request_id": label, "model": "test",
        "state": "completed", "submitted": submitted, "started": started,
        "finished": finished,
    }


def test_serialized_overlapping_submissions() -> None:
    records = [record("a", 1, 2, 4), record("b", 3, 4, 6)]
    assert all(evaluate(records, {"a", "b"}, "test").values())


def test_parallel_inference_fails() -> None:
    records = [record("a", 1, 2, 5), record("b", 3, 4, 6)]
    assert not evaluate(records, {"a", "b"}, "test")["serialized"]


def test_nonoverlapping_submissions_not_evidence() -> None:
    records = [record("a", 1, 2, 3), record("b", 4, 5, 6)]
    assert not evaluate(records, {"a", "b"}, "test")["overlap"]


def test_missing_completion_fails() -> None:
    assert not evaluate([record("a", 1, 2, 3)], {"a", "b"}, "test")["completed"]
