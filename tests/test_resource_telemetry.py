import json
import tempfile
import threading
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import pytest

from tris_local_ai import (
    Configuration,
    InferenceRequest,
    InferenceResponse,
    Message,
    OllamaClient,
)
from tris_local_ai.coordinator import CoordinatorClient, _Server
from tris_local_ai.request_queue import RequestQueue
from tris_local_ai.resource_manager import ResourceSnapshot


class Engine:
    def infer(self, request: InferenceRequest) -> InferenceResponse:
        return InferenceResponse(request.model, "ok")


def request() -> InferenceRequest:
    return InferenceRequest("fake", (Message("user", "private prompt"),))


def test_config_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIS_LOCAL_AI_STATE_DIR", str(tmp_path))
    assert Configuration.load().telemetry_interval_seconds == 2.0
    path = tmp_path / "config.toml"
    path.write_text("telemetry_interval_seconds = 0")
    assert Configuration.load().telemetry_interval_seconds == 0
    for value in ("true", "nan", "-1", "0.1", "3601"):
        path.write_text(f"telemetry_interval_seconds = {value}")
        with pytest.raises(ValueError):
            Configuration.load()


def test_host_summary_for_external_and_inference(tmp_path: Path) -> None:
    count = 0

    def sample() -> ResourceSnapshot:
        nonlocal count
        count += 1
        return ResourceSnapshot(1000 - min(count, 20), float(min(count, 100)), 30.0)

    journal = tmp_path / "journal.jsonl"
    queue = RequestQueue(
        Engine(), telemetry_sample=sample, telemetry_interval_seconds=0.02, journal=journal,
    )
    try:
        reservation = queue.reserve("trainer", "training")
        reservation.granted.result(3)
        deadline = monotonic() + 3
        while True:
            live = queue.diagnostics.snapshot()["live"][0]["resource_telemetry"]
            if live and live["sample_count"] >= 3:
                break
            assert monotonic() < deadline
            sleep(0.01)
        reservation.finish(released=True)
        reservation.completed.result(3)
        response = queue.submit(request(), "inference").result(3)
        records = queue.diagnostics.snapshot()["history"]
        for record in records:
            summary = record["resource_telemetry"]
            assert summary["scope"] == "host"
            assert summary["process_attribution"] == "unavailable"
            assert summary["closed"]
            assert summary["sample_count"] >= 2
            assert summary["sample_errors"] == 0
            assert summary["min_available_memory_bytes"] <= summary["first"]["available_memory_bytes"]
            assert summary["max_cpu_percent"] >= summary["first"]["cpu_percent"]
        assert records[0]["resource_telemetry"]["sample_count"] >= 4
        assert response.resource_telemetry == records[1]["resource_telemetry"]
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        assert rows[0]["kind"] == "external_compute"
        assert rows[1]["resource_telemetry"] == response.resource_telemetry
        assert "private prompt" not in journal.read_text()
    finally:
        queue.close()


def test_failed_observation_is_not_inference_failure() -> None:
    def sample() -> ResourceSnapshot:
        raise OSError("probe failed")

    queue = RequestQueue(Engine(), telemetry_sample=sample)
    try:
        response = queue.submit(request()).result(3)
        summary = response.resource_telemetry
        assert summary is not None
        assert summary["sample_errors"] >= 2
        assert summary["sample_count"] == 0
        assert summary["min_available_memory_bytes"] is None
        assert not queue.halted
    finally:
        queue.close()


def test_stalled_sampler_does_not_accumulate_or_block_work() -> None:
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def sample() -> ResourceSnapshot:
        nonlocal calls
        calls += 1
        entered.set()
        release.wait(5)
        return ResourceSnapshot(1000, 20.0, 30.0)

    queue = RequestQueue(Engine(), telemetry_sample=sample)
    try:
        response = queue.submit(request()).result(3)
        assert entered.is_set()
        assert response.content == "ok"
        assert response.resource_telemetry is not None
        assert response.resource_telemetry["sample_count"] == 0
        assert not response.resource_telemetry["closed"]
        next_response = queue.submit(request()).result(3)
        assert next_response.resource_telemetry is not None
        assert next_response.resource_telemetry["sample_errors"] == 1
        assert not next_response.resource_telemetry["closed"]
        assert calls == 1
        assert not queue.halted
    finally:
        release.set()
        queue.close()


def test_disabled_sampling() -> None:
    def sample() -> ResourceSnapshot:
        pytest.fail("disabled telemetry must not sample")

    queue = RequestQueue(Engine(), telemetry_sample=sample, telemetry_interval_seconds=0)
    try:
        assert queue.submit(request()).result(3).resource_telemetry is None
    finally:
        queue.close()


def test_provider_timings_and_ipc_summary() -> None:
    def transport(
        url: str, payload: dict[str, Any] | None, timeout: float,
    ) -> dict[str, Any]:
        return {
            "model": "fake", "message": {"content": "ok"}, "done": True,
            "total_duration": 1000, "load_duration": 200,
            "prompt_eval_duration": True, "eval_duration": -1,
        }

    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        config = Configuration(state_dir=Path(directory))
        engine = OllamaClient(config, transport)
        queue = RequestQueue(
            engine, telemetry_sample=lambda: ResourceSnapshot(1000, 20, 30),
        )
        with _Server(config.state_dir / "coordinator.sock", queue, config, engine) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                client = CoordinatorClient(config)
                result = client.infer(request())
                assert result.provider_timings_ns == {"total_duration": 1000, "load_duration": 200}
                assert result.resource_telemetry is not None
                assert result.resource_telemetry["scope"] == "host"
                record = client.status()["history"][0]
                assert record["provider_timings_ns"] == result.provider_timings_ns
                assert record["resource_telemetry"] == result.resource_telemetry
            finally:
                server.shutdown()
                worker.join(5)
                queue.close()
