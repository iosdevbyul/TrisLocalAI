import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from tris_local_ai.configuration import Configuration
from tris_local_ai.engine import InferenceRequest, InferenceResponse, Message
from tris_local_ai.request_queue import CoordinatorUnavailable, RequestQueue
from tris_local_ai.shared_process_lock import CoordinatorAlreadyRunning, SharedProcessLock


def request(content: str) -> InferenceRequest:
    return InferenceRequest("test", (Message("user", content),))


class BlockingEngine:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[str] = []

    def infer(self, value: InferenceRequest) -> InferenceResponse:
        content = value.messages[0].content
        self.calls.append(content)
        self.started.set()
        if not self.release.wait(5):
            raise RuntimeError("test deadline")
        return InferenceResponse(value.model, content)


def test_fifo_and_cancel() -> None:
    engine = BlockingEngine()
    queue = RequestQueue(engine)
    try:
        first = queue.submit(request("first"))
        assert engine.started.wait(3)
        cancelled = queue.submit(request("cancelled"))
        last = queue.submit(request("last"))
        assert cancelled.cancel()
        assert engine.calls == ["first"]
        engine.release.set()
        assert first.result(3).content == "first"
        assert last.result(3).content == "last"
        assert engine.calls == ["first", "last"]
    finally:
        engine.release.set()
        queue.close()


def test_lock_excludes_other_process(tmp_path: Path) -> None:
    path = tmp_path / "state"
    with SharedProcessLock(path):
        with pytest.raises(CoordinatorAlreadyRunning):
            with SharedProcessLock(path):
                pass
        code = (
            "import sys; from pathlib import Path; "
            "from tris_local_ai.shared_process_lock import SharedProcessLock; "
            "SharedProcessLock(Path(sys.argv[1])).__enter__()"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, str(path)], capture_output=True, timeout=10
        )
        assert result.returncode != 0
        assert b"CoordinatorAlreadyRunning" in result.stderr
    with SharedProcessLock(path):
        pass


def test_unknown_outcome_halts_queue() -> None:
    class FailedEngine:
        def infer(self, value: InferenceRequest) -> InferenceResponse:
            raise RuntimeError("unknown")

    queue = RequestQueue(FailedEngine())
    try:
        with pytest.raises(RuntimeError, match="unknown"):
            queue.submit(request("first")).result(3)
        assert queue.halted
        with pytest.raises(CoordinatorUnavailable):
            queue.submit(request("second"))
    finally:
        queue.close()


def test_two_client_processes() -> None:
    # Short Unix socket path, including on macOS.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory)
        config = Configuration(state_dir=path)
        server_code = """
import sys, time
from pathlib import Path
from tris_local_ai.configuration import Configuration
from tris_local_ai.coordinator import serve
from tris_local_ai.engine import InferenceResponse

class Engine:
    def infer(self, request):
        with open(Path(sys.argv[1]) / "trace", "a") as file:
            file.write("start " + request.messages[0].content + "\\n")
        time.sleep(0.2)
        with open(Path(sys.argv[1]) / "trace", "a") as file:
            file.write("end " + request.messages[0].content + "\\n")
        return InferenceResponse(request.model, request.messages[0].content)

serve(Configuration(state_dir=Path(sys.argv[1])), Engine())
"""
        client_code = """
import sys
from pathlib import Path
from tris_local_ai.configuration import Configuration
from tris_local_ai.coordinator import CoordinatorClient
from tris_local_ai.engine import InferenceRequest, Message
client = CoordinatorClient(Configuration(state_dir=Path(sys.argv[1])))
print(client.infer(InferenceRequest("test", (Message("user", sys.argv[2]),))).content)
"""
        server = subprocess.Popen([sys.executable, "-c", server_code, str(path)])
        clients: list[subprocess.Popen[bytes]] = []
        try:
            deadline = time.monotonic() + 10
            while not (config.state_dir / "coordinator.sock").exists():
                assert server.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.02)
            for label in ("a", "b"):
                clients.append(subprocess.Popen(
                    [sys.executable, "-c", client_code, str(path), label],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                ))
            for client, label in zip(clients, ("a", "b"), strict=True):
                out, err = client.communicate(timeout=10)
                assert client.returncode == 0, err
                assert out.strip() == label.encode()
            trace = (path / "trace").read_text().splitlines()
            assert trace in (
                ["start a", "end a", "start b", "end b"],
                ["start b", "end b", "start a", "end a"],
            )
        finally:
            for client in clients:
                if client.poll() is None:
                    client.kill()
                client.wait(timeout=5)
            server.terminate()
            server.wait(timeout=5)
        assert (path / "unclean-shutdown").exists()
        from tris_local_ai.coordinator import serve

        with pytest.raises(CoordinatorUnavailable, match="did not shut down cleanly"):
            serve(config, BlockingEngine())
