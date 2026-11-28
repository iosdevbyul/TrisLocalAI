"""Retry only operations known not to have dispatched inference."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    initial_delay: float = 0.25
    max_delay: float = 2.0
    max_attempts: int = 6

    def __post_init__(self) -> None:
        if not 0 < self.initial_delay <= self.max_delay or self.max_attempts < 1:
            raise ValueError("Invalid retry policy")

    def delay(self, attempt: int) -> float | None:
        """Return delay after a failed pre-dispatch attempt, or stop."""
        if attempt < 1:
            raise ValueError("Attempt must be positive")
        if attempt >= self.max_attempts:
            return None
        multiplier = 1 << min(attempt - 1, 30)
        return min(self.max_delay, self.initial_delay * multiplier)
