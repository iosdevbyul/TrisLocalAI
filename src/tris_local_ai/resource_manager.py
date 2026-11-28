"""Host resource sampling and conservative admission decisions."""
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


class ResourceManager:
    def __init__(
        self, config: Configuration, sample: Callable[[], ResourceSnapshot] = sample_resources
    ) -> None:
        self._config = config
        self._sample = sample

    def permits_inference(self) -> bool:
        snapshot = self._sample()
        return (
            snapshot.available_memory_bytes >= self._config.min_available_memory_bytes
            and snapshot.cpu_percent <= self._config.max_cpu_percent
            and snapshot.swap_percent <= self._config.max_swap_percent
        )
