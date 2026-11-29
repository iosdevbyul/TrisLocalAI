"""Cooperative exclusive external compute grant. No work is executed here."""
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Event, Lock
from time import monotonic


@dataclass(frozen=True, slots=True)
class ComputeLease:
    """Server-issued deadline for a cooperative reservation on this host.

    This is timing information, not proof that the coordinator remains healthy.
    The deadline does not extend and is not a wall-clock timestamp.
    """

    request_id: str
    workload: str
    max_seconds: float
    deadline_monotonic: float

    def remaining_seconds(self) -> float:
        """Return the nonnegative remaining budget on the host monotonic clock."""
        return max(0.0, self.deadline_monotonic - monotonic())

    @property
    def expired(self) -> bool:
        """Whether the local clock has reached the server-issued deadline."""
        return self.remaining_seconds() <= 0


class Reservation:
    def __init__(self, request_id: str, max_seconds: float) -> None:
        self.request_id = request_id
        self.max_seconds = max_seconds
        self.granted: Future[None] = Future()
        self.completed: Future[None] = Future()
        self._event = Event()
        self._lock = Lock()
        self._released = False
        self._deadline = 0.0

    def activate(self) -> None:
        with self._lock:
            self._deadline = monotonic() + self.max_seconds
        self.granted.set_result(None)

    @property
    def deadline(self) -> float:
        with self._lock:
            return self._deadline

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline - monotonic())

    def finish(self, *, released: bool) -> None:
        # Disconnect, timeout and explicit release race; first outcome wins.
        with self._lock:
            if not self._event.is_set():
                self._released = released and monotonic() < self._deadline
                self._event.set()

    def wait(self) -> bool:
        if not self._event.wait(max(0.0, self._deadline - monotonic())):
            self.finish(released=False)
        with self._lock:
            return self._released
