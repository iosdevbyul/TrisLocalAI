# Model lifecycle

The default coordinator wraps its Ollama adapter in ModelLifecycleManager. Every managed
chat request sets a positive keep_alive in seconds (default 300). Ollama loads the model
on demand and expires it after idle retention; no explicit unload or separate timer is
issued. This avoids an unload racing with queued or active inference. The manager tracks
idle, inferring and unknown outcomes and rejects overlap. Queue admission is still owned
by RequestQueue. A transport failure leaves the manager unknown and the coordinator
halted; existing manual crash recovery applies.

Residency is observed via /api/ps, not inferred from the last completed model. Ollama
may evict a model earlier under memory pressure; queued requests may outlast retention.
No guarantee of residency across model switches or external clients is made. Direct
Ollama access bypasses the manager. Actual model residency and timing need target-host
verification. Explicit administrative unload and queue-aware retention are deferred.
