"""Bounded observational host telemetry; never a workload attribution or admission gate."""
from collections.abc import Callable
from dataclasses import asdict
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

from .resource_manager import ResourceSnapshot


class ResourceTelemetry:
    def __init__(
        self, sample: Callable[[], ResourceSnapshot], interval: float,
        publish: Callable[[dict[str, Any]], None], gate: Lock,
    ) -> None:
        self._sample = sample
        self._interval = interval
        self._publish = publish
        self._gate = gate
        self._stop = Event()
        self._started = monotonic()
        self._data: dict[str, Any] = {
            "scope": "host", "process_attribution": "unavailable",
            "interval_seconds": interval, "sample_count": 0, "sample_errors": 0,
            "first": None, "last": None, "min_available_memory_bytes": None,
            "max_cpu_percent": None, "max_swap_percent": None, "closed": False,
        }
        self._thread = Thread(target=self._run, name="tris-local-ai-telemetry", daemon=True)

    def initial_summary(self) -> dict[str, Any]:
        return dict(self._data)

    def _observe(self) -> None:
        try:
            sample = self._sample()
            if not (
                type(sample.available_memory_bytes) is int
                and sample.available_memory_bytes >= 0
                and 0 <= sample.cpu_percent <= 100
                and 0 <= sample.swap_percent <= 100
            ):
                raise ValueError("Invalid resource sample")
            snapshot = {**asdict(sample), "offset_seconds": monotonic() - self._started}
            if self._data["sample_count"] == 0:
                self._data["first"] = snapshot
                self._data["min_available_memory_bytes"] = sample.available_memory_bytes
                self._data["max_cpu_percent"] = sample.cpu_percent
                self._data["max_swap_percent"] = sample.swap_percent
            else:
                self._data["min_available_memory_bytes"] = min(
                    self._data["min_available_memory_bytes"], sample.available_memory_bytes,
                )
                self._data["max_cpu_percent"] = max(
                    self._data["max_cpu_percent"], sample.cpu_percent,
                )
                self._data["max_swap_percent"] = max(
                    self._data["max_swap_percent"], sample.swap_percent,
                )
            self._data["last"] = snapshot
            self._data["sample_count"] += 1
        except Exception:  # noqa: BLE001 - observation failures must not abort work.
            self._data["sample_errors"] += 1
        self._publish(dict(self._data))

    def _run(self) -> None:
        try:
            self._observe()
            while not self._stop.wait(self._interval):
                self._observe()
            self._observe()
            self._data["closed"] = True
            self._publish(dict(self._data))
        finally:
            self._gate.release()

    def start(self) -> None:
        if not self._gate.acquire(blocking=False):
            raise RuntimeError("Previous sampler still active")
        try:
            self._thread.start()
        except RuntimeError:
            self._gate.release()
            raise

    def stop(self) -> None:
        # Bound the queue's wait even if an OS sampling call becomes stuck.
        self._stop.set()
        self._thread.join(timeout=0.5)
