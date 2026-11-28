from tris_local_ai.diagnostics import Diagnostics
from tris_local_ai.engine import InferenceRequest, InferenceResponse, Message
from tris_local_ai.request_queue import RequestQueue


class Engine:
    def infer(self, request: InferenceRequest) -> InferenceResponse:
        return InferenceResponse(request.model, "private response", 2, 3)


def test_history_is_bounded() -> None:
    diagnostics = Diagnostics(history_size=1)
    for _ in range(2):
        identifier = diagnostics.submitted("research", "test")
        diagnostics.state(identifier, "running")
        diagnostics.finished(identifier, "completed")
    snapshot = diagnostics.snapshot()
    assert len(snapshot["history"]) == 1
    assert snapshot["counts"] == {"completed": 2}
    assert snapshot["live"] == []


def test_queue_records_metadata_only() -> None:
    queue = RequestQueue(Engine())
    try:
        request = InferenceRequest("test", (Message("user", "private prompt"),))
        assert queue.submit(request, "research").result(3).content == "private response"
        snapshot = queue.diagnostics.snapshot()
        record = snapshot["history"][0]
        assert record["client"] == "research"
        assert record["state"] == "completed"
        assert record["prompt_tokens"] == 2
        assert record["completion_tokens"] == 3
        assert record["wait_seconds"] >= 0
        assert record["execution_seconds"] >= 0
        assert "private prompt" not in str(snapshot)
        assert "private response" not in str(snapshot)
    finally:
        queue.close()
