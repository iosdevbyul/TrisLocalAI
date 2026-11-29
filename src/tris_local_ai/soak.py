"""Opt-in repeated real multi-process validation with host resource observations."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from .configuration import Configuration
from .validate_multi_process import validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=Configuration.load().model)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or not 0 <= args.interval <= 3600:
        parser.error("Invalid soak limits")
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = monotonic()
    completed = 0
    for index in range(args.rounds):
        print(f"Round {index + 1}/{args.rounds}: running", flush=True)
        try:
            passed = validate(args.output_dir / f"round-{index + 1:03}.json", args.model)
        except Exception as exc:  # noqa: BLE001 - record infrastructure failure and stop.
            (args.output_dir / "summary.json").write_text(
                json.dumps({
                    "requested_rounds": args.rounds, "completed_rounds": completed,
                    "elapsed_seconds": monotonic() - started, "passed": False,
                    "state": "failed", "error": type(exc).__name__,
                }, indent=2), encoding="utf-8",
            )
            raise
        if passed:
            completed += 1
        summary = {
            "requested_rounds": args.rounds,
            "completed_rounds": completed,
            "elapsed_seconds": monotonic() - started,
            "passed": completed == args.rounds,
            "state": "failed" if not passed else (
                "completed" if completed == args.rounds else "running"
            ),
        }
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"Round {index + 1}: {'PASSED' if passed else 'FAILED'}", flush=True)
        if not passed:
            raise SystemExit(1)
        if index + 1 < args.rounds:
            sleep(args.interval)


if __name__ == "__main__":
    main()
