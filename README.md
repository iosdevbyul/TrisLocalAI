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

## Client API

Use the installed coordinator, not a separate direct Ollama connection:

    from tris_local_ai import Configuration, InferenceRequest, Message
    from tris_local_ai.coordinator import CoordinatorClient

    config = Configuration.load()
    client = CoordinatorClient(config, client="my-application")
    response = client.infer(InferenceRequest(
        config.model,
        (Message("user", "Return a JSON object."),),
        format="json",
    ))
    print(response.content)

The call is synchronous. QueueFull and QueueExpired indicate admission failure;
CoordinatorUnavailable or other LocalAIError may indicate uncertain inference
outcome. Do not automatically retry uncertain outcomes or fall back to direct
Ollama. No streaming or arbitrary generation options in the shared contract.
Use matching configuration and pin the dependency to an approved revision.

The isolated fault-validation command uses a fake engine and does not interrupt
the installed coordinator. See release-readiness.md for acceptance gates.
