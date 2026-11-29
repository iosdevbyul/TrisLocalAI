# TrisLocalAI

Local serialized Ollama inference coordinator for independent Python clients.
Requires Python 3.11+ and a separately installed Ollama server with the selected
model available. Development version; real Intel Mac acceptance is pending.

## macOS installation (explicit opt-in)

From a stable checkout, run `bash scripts/install-macos.sh`. This installs a
virtual environment and prepares a per-user launch agent without loading it.
The Ollama server must already be reachable. No model is downloaded.

Use `.venv/bin/tris-local-ai-service start` to load the agent,
`.venv/bin/tris-local-ai health` to check health,
and `.venv/bin/tris-local-ai-service stop` to unload it.
Uninstall removes the agent only; state and logs remain.

See [installation](docs/installation.md), [real validation](docs/real-validation.md),
and [recovery](docs/recovery-soak.md).

See [release readiness](docs/release-readiness.md) for configuration, retention and upgrade checks.
