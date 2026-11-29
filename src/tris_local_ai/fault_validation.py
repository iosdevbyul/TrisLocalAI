"""Isolated process-crash acceptance using a controlled fake engine, never Ollama."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic, sleep

from .configuration import Configuration
from .coordinator import CoordinatorClient, serve
from .engine import InferenceRequest, InferenceResponse, Message
from .recovery import recover
from .request_queue import CoordinatorUnavailable


class ControlledEngine:
    def __init__(self, path: Path, block: bool) -> None:
        self.path = path
        self.block = block

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        with (self.path / "dispatches").open("a", encoding="utf-8") as stream:
            stream.write(request.messages[0].content + "\n")
            stream.flush()
        if self.block:
            sleep(60)
        return InferenceResponse(request.model, "ok")


def _start(path: Path, block: bool) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "tris_local_ai.fault_validation",
         "--worker", str(path), "--mode", "block" if block else "respond"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _wait_running(path: Path, process: subprocess.Popen[bytes]) -> None:
    deadline = monotonic() + 10
    while not (path / "coordinator.sock").exists():
        if process.poll() is not None or monotonic() >= deadline:
            raise RuntimeError("Isolated coordinator failed to start")
        sleep(0.02)


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


def validate_fault() -> dict[str, bool]:
    with tempfile.TemporaryDirectory(prefix="tla-", dir="/tmp") as directory:
        path = Path(directory)
        config = Configuration(state_dir=path)
        request = InferenceRequest("fake", (Message("user", "original"),))
        server = _start(path, True)
        client: subprocess.Popen[bytes] | None = None
        checks: dict[str, bool] = {}
        try:
            _wait_running(path, server)
            client = subprocess.Popen(
                [sys.executable, "-m", "tris_local_ai.fault_validation",
                 "--worker", str(path), "--mode", "client"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            deadline = monotonic() + 10
            while True:
                live = CoordinatorClient(config).status()["live"]
                trace = path / "dispatches"
                if any(row["state"] == "running" for row in live) and trace.exists():
                    if trace.read_text(encoding="utf-8").splitlines() == ["original"]:
                        break
                if monotonic() >= deadline or client.poll() is not None:
                    raise RuntimeError("Request did not reach controlled engine")
                sleep(0.02)
            checks["active_dispatch_observed"] = True
            _stop(server)
            checks["client_unknown_outcome"] = client.wait(timeout=10) == 3
            checks["crash_marker_retained"] = (path / "unclean-shutdown").exists()
            blocked = _start(path, False)
            try:
                checks["restart_blocked"] = blocked.wait(timeout=10) != 0
            finally:
                _stop(blocked)
            checks["no_replay_before_recovery"] = (
                trace.read_text(encoding="utf-8").splitlines() == ["original"]
            )
            # The controlled engine was in the killed process; no external inference exists.
            checks["explicit_recovery"] = recover(config, confirmed_idle=True)
            checks["stale_socket_removed"] = not (path / "coordinator.sock").exists()
            server = _start(path, False)
            _wait_running(path, server)
            fresh = InferenceRequest("fake", (Message("user", "fresh"),))
            checks["fresh_request_succeeded"] = CoordinatorClient(config).infer(fresh).content == "ok"
            checks["no_replay_after_recovery"] = (
                trace.read_text(encoding="utf-8").splitlines() == ["original", "fresh"]
            )
            return checks
        finally:
            if client is not None:
                _stop(client)
            _stop(server)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--mode", choices=("block", "respond", "client"))
    args = parser.parse_args()
    if args.worker is not None:
        config = Configuration(state_dir=args.worker)
        if args.mode == "client":
            try:
                CoordinatorClient(config).infer(
                    InferenceRequest("fake", (Message("user", "original"),))
                )
            except CoordinatorUnavailable:
                raise SystemExit(3) from None
            raise SystemExit(4)
        serve(config, ControlledEngine(args.worker, args.mode == "block"))
        return
    if args.output is None or args.output.exists():
        parser.error("A new --output path is required")
    checks = validate_fault()
    passed = all(checks.values())
    report = {"engine": "controlled_fake", "checks": checks, "passed": passed}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Fault validation {'PASSED' if passed else 'FAILED'}", flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
