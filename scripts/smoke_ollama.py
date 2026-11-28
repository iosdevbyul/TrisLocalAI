"""Opt-in real Ollama smoke test; run only when the server is idle."""
import json

from tris_local_ai import Configuration, InferenceRequest, Message, OllamaClient


def main() -> None:
    config = Configuration()
    client = OllamaClient(config)
    print("Ollama:", client.version())
    if config.model not in client.available_models():
        raise SystemExit("Configured model is not installed")
    response = client.infer(InferenceRequest(
        config.model,
        (Message("user", 'Return a JSON object containing the key "ok" with value true.'),),
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    ))
    if json.loads(response.content) != {"ok": True}:
        raise SystemExit("Unexpected smoke response")
    print("Structured inference passed:", response.model)


if __name__ == "__main__":
    main()
