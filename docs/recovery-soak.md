# Recovery and soak testing

The CLI handles SIGTERM like Ctrl-C and drains admitted work, with no new
admission once shutdown starts. It does not terminate Ollama or interrupt an
active inference. A second interrupt or forced kill can leave a crash marker.

After an unclean shutdown, inspect Ollama and independently establish that no
inference remains in flight. A loaded model or a successful version check is
not proof of idle. Only then run:

    python -m tris_local_ai.coordinator recover --confirm-ollama-idle

Recovery acquires the coordinator lock, removes a stale socket and clears the
marker. It never replays requests. Start the service explicitly afterward.

    python -m tris_local_ai.coordinator health
    python -m tris_local_ai.soak --rounds 10 --interval 30 --output-dir soak-report

Health checks service status and Ollama version, not actual inference.
The soak command uses the real acceptance harness repeatedly and stops on
failure and prints each round's start and result. Reports contain host resource observations, not proof of absence of
memory leaks. Actual host execution is required.

Terminal request metadata is appended to diagnostics.jsonl in the private state
directory and fsynced. A journal error is visible in status/health but does not
replay inference or replace its result. In-memory history still resets on restart.
The journal rotates at a configurable size, retaining a bounded number of backups.
Operators should archive required history before rotation. In-flight records are not persisted or recovered. No prompt or response
content is written by diagnostics.
