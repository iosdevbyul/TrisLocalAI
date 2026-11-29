"""Explicit per-user macOS launch agent management."""
import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from .configuration import Configuration
from .ollama_client import OllamaClient
from .shared_process_lock import SharedProcessLock, private_state_dir

LABEL = "ai.tris.local.coordinator"


def launch_agent(
    python: Path, state_dir: Path, log_dir: Path
) -> dict[str, Any]:
    return {
        "Label": LABEL,
        "ProgramArguments": [str(python), "-m", "tris_local_ai.coordinator", "serve"],
        "EnvironmentVariables": {"TRIS_LOCAL_AI_STATE_DIR": str(state_dir)},
        "RunAtLoad": True,
        "KeepAlive": False,
        "ExitTimeOut": 2400,
        "StandardOutPath": str(log_dir / "stdout.log"),
        "StandardErrorPath": str(log_dir / "stderr.log"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("install", "start", "stop", "status", "uninstall", "rotate-logs"))
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Launch agents require macOS")
    config = Configuration.load()
    path = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{LABEL}"
    if args.command == "install":
        client = OllamaClient(config)
        client.version()
        if config.model not in client.available_models():
            parser.error("Configured Ollama model is not installed")
        directory = private_state_dir(config.state_dir)
        with SharedProcessLock(directory):
            logs = private_state_dir(directory / "logs")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                plistlib.dump(launch_agent(Path(sys.executable), directory, logs), stream)
        print(f"Installed {path}; start explicitly")
    elif args.command == "start":
        if not path.is_file():
            parser.error("Install the launch agent first")
        directory = private_state_dir(config.state_dir)
        with SharedProcessLock(directory):
            if (
                (directory / "unclean-shutdown").exists()
                or (directory / "external-compute-active").exists()
            ):
                parser.error("Explicit recovery required before start")
        subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    elif args.command == "stop":
        subprocess.run(["launchctl", "bootout", target], check=True)
    elif args.command == "status":
        subprocess.run(["launchctl", "print", target], check=True)
    elif args.command == "rotate-logs":
        result = subprocess.run(
            ["launchctl", "print", target], check=False, capture_output=True
        )
        if result.returncode == 0:
            parser.error("Stop the service before rotating logs")
        with SharedProcessLock(config.state_dir):
            logs = private_state_dir(config.state_dir / "logs")
            for name in ("stdout.log", "stderr.log"):
                source = logs / name
                backup = logs / f"{name}.1"
                if source.is_symlink() or backup.is_symlink():
                    raise OSError("Unsafe log path")
                if source.exists():
                    source.replace(backup)
        print("Service logs rotated; previous generation retained")
    else:
        # Refuse removal while a service is registered; never silently kill it.
        result = subprocess.run(
            ["launchctl", "print", target], check=False, capture_output=True
        )
        if result.returncode == 0:
            parser.error("Stop the service before uninstalling")
        with SharedProcessLock(config.state_dir):
            path.unlink(missing_ok=True)
        print("Launch agent removed; state and logs retained")


if __name__ == "__main__":
    main()
