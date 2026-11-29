"""Cooperative exclusive external compute grant. No work is executed here."""
from concurrent.futures import Future
from threading import Event, Lock


class Reservation:
    def __init__(self, request_id: str, max_seconds: float) -> None:
        self.request_id = request_id
        self.max_seconds = max_seconds
        self.granted: Future[None] = Future()
        self.completed: Future[None] = Future()
        self._event = Event()
        self._lock = Lock()
        self._released = False

    def finish(self, *, released: bool) -> None:
        # Disconnect, timeout and explicit release race; first outcome wins.
        with self._lock:
            if not self._event.is_set():
                self._released = released
                self._event.set()

    def wait(self) -> bool:
        if not self._event.wait(self.max_seconds):
            self.finish(released=False)
        with self._lock:
            return self._released
