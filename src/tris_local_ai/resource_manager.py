"""Host resource sampling and conservative admission decisions."""
import sys
from collections.abc import Callable
from dataclasses import dataclass

import psutil

from .configuration import Configuration


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    available_memory_bytes: int
    cpu_percent: float
    swap_percent: float


def sample_resources() -> ResourceSnapshot:
    return ResourceSnapshot(
        available_memory_bytes=psutil.virtual_memory().available,
        cpu_percent=psutil.cpu_percent(interval=0.1),
        swap_percent=psutil.swap_memory().percent,
    )


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    snapshot: ResourceSnapshot
    reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def permitted(self) -> bool:
        return not self.reasons


class ResourceManager:
    def __init__(
        self, config: Configuration, sample: Callable[[], ResourceSnapshot] = sample_resources,
        *, platform: str = sys.platform
    ) -> None:
        self._config = config
        self._sample = sample
        self._platform = platform

    def assess(self) -> AdmissionDecision:
        snapshot = self._sample()
        reasons: list[str] = []
        warnings: list[str] = []
        if snapshot.available_memory_bytes < self._config.min_available_memory_bytes:
            reasons.append("low_available_memory")
        if snapshot.cpu_percent > self._config.max_cpu_percent:
            reasons.append("high_cpu")
        if snapshot.swap_percent > self._config.max_swap_percent:
            if (
                self._platform == "darwin"
                and snapshot.available_memory_bytes >= max(
                    self._config.min_available_memory_bytes,
                    self._config.macos_high_swap_min_available_bytes,
                )
            ):
                warnings.append("high_swap_with_memory_headroom")
            else:
                reasons.append("high_swap")
        return AdmissionDecision(snapshot, tuple(reasons), tuple(warnings))

    def permits_inference(self) -> bool:
        return self.assess().permitted
