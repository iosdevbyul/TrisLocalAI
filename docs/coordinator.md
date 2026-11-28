# Local coordinator (initial implementation)

Run `python -m tris_local_ai.coordinator` in one terminal. All clients must use the same
TRIS_LOCAL_AI_STATE_DIR (default ~/.local/state/tris-local-ai), owned by the current user,
mode 0700. Use a short absolute path on macOS due to Unix socket path limits.

`from tris_local_ai.coordinator import CoordinatorClient` provides the same infer contract
as the engine. Requests are bounded FIFO in admission order (not socket arrival order).
One worker executes at a time. Queue timeout cancels work only if it has not started.
An admitted request may continue if its client disconnects. Queue capacity is 32 pending.
No automatic retry. Engine errors halt further inference conservatively.

Ctrl-C stops admission and drains accepted work. A crash or engine failure leaves a
marker; the service refuses to restart until an operator verifies there is no remaining
Ollama inference, resolves the underlying error and removes the marker while the service
is stopped. Never delete coordinator.lock. A marker is not a durable job journal.
Queued work is lost on process crash and is never automatically replayed. Persistent
request history, explicit cancellation, bounded IPC connection handlers, model lifecycle,
and resource control are subsequent work. The service cannot serialize direct Ollama
calls or coordinators using other state directories. No real Ollama test is implied by CI.
