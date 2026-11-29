"""Opt-in real Ollama validation against an already running coordinator."""
import argparse
import json
import platform
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from .configuration import Configuration
from .coordinator import CoordinatorClient
from .engine import InferenceRequest, Message
from .ollama_client import OllamaClient
from .shared_process_lock import CoordinatorAlreadyRunning, SharedProcessLock


def worker(label: str, model: str) -> None:
    client = CoordinatorClient(client=label)
    request = InferenceRequest(
        model,
        (Message("user", 'Return exactly the JSON object {"ok": true}.'),),
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    )
    response = client.infer(request)
    value = json.loads(response.content)
    if value != {"ok": True}:
        raise ValueError("Unexpected structured response")
    print(json.dumps({"client": label, "model": response.model, "ok": True}))


def evaluate(
    records: list[dict[str, Any]], labels: set[str], model: str
) -> dict[str, bool]:
    selected = [record for record in records if record.get("client") in labels]
    complete = (
        len(selected) == len(labels)
        and {record["client"] for record in selected} == labels
        and all(
            record["state"] == "completed"
            and record["model"] == model
            and record["started"] is not None
            and record["finished"] is not None
            for record in selected
        )
    )
    if not complete:
        return {"completed": False, "serialized": False, "fifo": False, "overlap": False}
    ordered = sorted(selected, key=lambda item: item["started"])
    pairs = list(pairwise(ordered))
    return {
        "completed": True,
        "serialized": all(a["finished"] <= b["started"] for a, b in pairs),
        "fifo": [item["request_id"] for item in ordered] == [
            item["request_id"] for item in sorted(selected, key=lambda item: item["submitted"])
        ],
        "overlap": any(b["submitted"] < a["finished"] for a, b in pairs),
    }


def validate(output: Path, model: str) -> bool:
    config = Configuration.load()
    client = CoordinatorClient(config)
    ollama = OllamaClient(config)
    before = client.status()
    if before.get("live") or before.get("halted"):
        raise RuntimeError("Use an idle, healthy coordinator for validation")
    version = ollama.version()
    if model not in ollama.available_models():
        raise RuntimeError("Requested model is not installed")
    locked = False
    try:
        with SharedProcessLock(config.state_dir):
            pass
    except CoordinatorAlreadyRunning:
        locked = True
    if not locked:
        raise RuntimeError("Coordinator does not own the expected lock")
    prefix = uuid4().hex[:12]
    labels = [f"validation-{prefix}-{i}" for i in range(2)]
    children: list[subprocess.Popen[str]] = []
    results: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    deadline = monotonic() + config.queue_timeout + config.request_timeout * 2 + 30
    loaded_before = ollama.loaded_models()
    try:
        for label in labels:
            children.append(subprocess.Popen(
                [sys.executable, "-m", "tris_local_ai.validate_multi_process", "--worker", label, "--model", model],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
        while any(child.poll() is None for child in children):
            if monotonic() >= deadline:
                raise TimeoutError("Validation deadline exceeded")
            status = client.status()
            samples.append({"time": monotonic(), "resources": status["resources"],
                            "live": status["live"], "lifecycle": status.get("lifecycle")})
            sleep(0.5)
        for child, label in zip(children, labels, strict=True):
            stdout, _ = child.communicate(timeout=5)
            result: dict[str, Any] = {"client": label, "exit_code": child.returncode}
            if child.returncode == 0:
                result["response"] = json.loads(stdout)
            results.append(result)
        after = client.status()
        checks = evaluate(after["history"], set(labels), model)
        checks["lock_exclusive"] = locked
        checks["children_succeeded"] = all(item["exit_code"] == 0 for item in results)
        checks["coordinator_healthy"] = not after["halted"]
        report = {
            "passed": all(checks.values()), "checks": checks, "model": model,
            "ollama_version": version, "platform": platform.platform(),
            "loaded_before": loaded_before, "loaded_after": ollama.loaded_models(),
            "clients": results, "samples": samples, "before": before, "after": after,
        }
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return all(checks.values())
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=Configuration.load().model)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.model)
        return
    if args.output is None:
        parser.error("--output is required")
    if args.output.exists():
        parser.error("Output must not already exist")
    passed = validate(args.output, args.model)
    print(f"Validation {'PASSED' if passed else 'FAILED'}: {args.output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
