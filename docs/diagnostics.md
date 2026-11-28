# Diagnostics

Run the coordinator with python -m tris_local_ai.coordinator serve.
In a second terminal run python -m tris_local_ai.coordinator status.
Both must use the same state directory. CoordinatorClient(client="research") sets
an optional caller-supplied label (not an authenticated identity).

Status includes live queue records, the last 100 terminal records, lifetime counts
for the current service process, wait and execution seconds, token counts when
available, host resource measurements, and managed lifecycle state. Prompt and
response text are excluded; exception types, not messages, are recorded. Client
labels and model names are metadata and should not contain secrets. History is
memory-only and resets on restart. Lifecycle state is not actual Ollama residency.
The status operation does not submit inference or modify model state.
