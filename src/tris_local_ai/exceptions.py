"""Transport and protocol errors."""


class LocalAIError(Exception):
    """Base inference error."""


class InvalidRequest(LocalAIError, ValueError):
    """Request rejected before inference dispatch."""


class ExecutionTimedOut(LocalAIError):
    """Execution deadline elapsed; work may still be active. Never replay."""


class TransportError(LocalAIError):
    """Request failed; execution outcome may be unknown."""


class HTTPError(LocalAIError):
    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"Ollama HTTP status {status}")


class ProtocolError(LocalAIError):
    """Unexpected response from the engine."""
