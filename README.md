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

Protocol v2 supports optional temperature, seed, num_ctx, num_predict, top_p,
top_k, repeat_penalty and top-level think. Extended requests negotiate on the
same IPC connection before submission; old clients remain supported. The
coordinator permits its configured model and rejects explicit context or
prediction limits above its operator-configured ceilings (8192 and 4096 by
default). These ceilings are provisional, not measured memory reservations.
The existing resource gate, global timeouts and keep-alive remain in force.
Responses expose raw optional done_reason, coordinator request_id and measured
queue/inference durations in milliseconds. Missing upstream metadata remains
None. The shared API remains chat-only. No automatic inference retry.
Use matching configuration and pin the dependency to an approved revision.

The isolated fault-validation command uses a fake engine and does not interrupt
the installed coordinator. See release-readiness.md for acceptance gates.

### Contract v2 limits and compatibility

`think` accepts bool or None only. Named thinking levels are intentionally
unsupported until model-specific capability verification is available.
A bool is forwarded exactly; Ollama may apply model-specific thinking behavior.
Verify the actual installed model/version before relying on disabled thinking.
See https://docs.ollama.com/capabilities/thinking.

For callers that need response metadata even without generation options, use
`client.infer(request, require_response_metadata=True)`. This negotiates v2
before dispatch and rejects an old coordinator. A missing upstream done_reason
is still None; applications must decide whether the response is usable.
Missing negotiated coordinator metadata is an uncertain-result error, not a
safe-to-retry rejection.

Integer generation options must be nonnegative signed 32-bit integers;
num_ctx and num_predict must be positive (no unlimited sentinel).
Numeric sampling options must be finite, nonnegative and within float32 range;
top_p must be between 0 and 1. Operator ceilings constrain explicit token
options only. Omitted options retain upstream defaults. Resource sampling
does not reserve memory or guarantee model capacity.

## External compute reservation

Cooperating callers can acquire an exclusive slot from the same bounded FIFO as
inference. The work stays entirely in the caller process:

    client = CoordinatorClient(config, client="training-process")
    with client.reserve_compute("ml-training") as reservation_id:
        model.fit(X_train, y_train)
        # Join all child workers before leaving this scope.

The grant is connection-bound. Normal context exit asserts all external work
(including descendants) has ended and waits for release acknowledgement.
An exception leaving the body, disconnect, timeout or ambiguous completion
halts the coordinator; no automatic release or retry. Handle a known training
failure inside the body only after joining every worker, if safe to release.
No inference or nested reservation in the same process while pending/active;
use distinct labels for independent processes. No OS enforcement, process
termination, memory allocation, GPU policy change, or training implementation.
Uncooperative processes and retained idle Ollama model memory are not controlled.

The operator-only `reservation_max_seconds` defaults to 3600. This is a
maximum grant lifetime, not an external process kill deadline. The existing
queue timeout and resource gate apply before granting. Keep work bounded and
stop/join it before the deadline. On loss of the coordinator, stop external work
and verify descendants have ended; a restarted coordinator is blocked by
`external-compute-active` and the unclean marker until explicit recovery.
Never use an older binary to bypass these markers. See release readiness.

Protocol remains v2; clients negotiate the additive
`external_compute_reservation` capability before submission. Old inference
clients remain compatible. Diagnostics distinguish `kind=external_compute`
and `workload` from inference records, without storing training data.

## Operator execution policy

The optional TOML keys below are set in the shared state directory's
config.toml by the operator, not by consumers. These are example values, not
hardware defaults:

    ollama_num_thread = 4
    ollama_num_gpu = 0

Absent keys preserve Ollama defaults. Explicit num_thread must be positive;
num_gpu must be nonnegative. The coordinator forwards these exact values as
Ollama runner options for every managed chat request. Consumer generation
options still reject num_thread/num_gpu. Clients can require a specific
operator configuration without changing it:

    response = client.infer(
        request, expected_execution_policy={"num_thread": 4, "num_gpu": 0},
    )

The additive v2 execution_policy capability is negotiated before submission.
The server rejects mismatches before enqueue, including an unconfigured value.
Status exposes the configured policy, not measured actual CPU threads or GPU
usage. Ollama runner settings are provider requests, not OS enforcement.
Actual backend behavior must be checked on the target machine. Python
training thread settings remain the external application's responsibility.

## Model identity verification

Research callers can opt in to identity verification, with or without an
expected digest. Use the complete SHA-256 digest, not a shortened model ID:

    request = InferenceRequest(
        config.model, messages,
        expected_model_digest=recorded_digest,
        require_model_identity=True,
    )
    response = client.infer(request)
    print(response.model_digest, response.ollama_version)

The optional operator config.toml key expected_model_digest pins the configured
model for every managed chat request, even old clients. Omitted pins and
requirements retain legacy behavior without extra identity probes.
Digests accept 64 hex characters, optionally prefixed by sha256:, and are
returned as lowercase hex. The additive v2 model_identity capability must be
negotiated for callers that require it.

Inside the exclusive inference slot, the adapter reads installed model identity
(/api/tags), any existing resident identity (/api/ps), and Ollama version.
It checks the tag, resident digest and version again after completed chat.
The resident model must be observed after the request. A pre-dispatch failure
raises ModelIdentityRejected without halting; a post-dispatch verification
failure raises ModelIdentityUnverified, discards the result and halts the
coordinator. Do not automatically replay either error. Verified digest and
version are returned and journaled; legacy unverified metadata is None.

These are before/after observations, not an atomic attestation of model weights.
Operators must prevent external model mutations, Ollama upgrades and direct
inference during research. Matching digests do not guarantee deterministic
generation. The optional pin also rejects direct generate calls rather than
bypassing verification.

## Per-request execution deadline

    request = InferenceRequest(
        config.model, messages, execution_timeout_seconds=90,
    )
    response = client.infer(request, require_response_metadata=True)

The optional execution_timeout_seconds is a positive finite duration, at most
86400 seconds and no greater than the operator's request_timeout. The additive
v2 execution_timeout capability is negotiated before submission. The deadline
starts at execution, after FIFO/resource admission, and includes model identity
checks and chat. The adapter caps individual transport waits to the remaining
budget. The queue watchdog enforces a monotonic wall-clock response deadline;
an admitted request cannot be cancelled by the caller.

On expiry the caller receives ExecutionTimedOut, the coordinator halts and the
running worker retains the slot until the engine call returns. Any late result
is discarded. While the call has not returned, diagnostics show
execution_timeout_unknown; after return the terminal record is failed with
ExecutionTimedOut. Neither the transport timeout nor the watchdog proves the
Ollama backend stopped. Pending and new compute work cannot run. Explicit
recovery still requires independent confirmation of idle work. Never replay an
uncertain inference or fall back to direct Ollama.

QueueExpired remains an admission-only failure; the reservation lifetime is
separate from inference execution. Omitted execution limits preserve the
existing global transport-timeout behavior (not a wall-clock guarantee).
Direct OllamaClient calls do not accept an explicit execution deadline; use
CoordinatorClient. Keep client and service configuration consistent.

## Resource telemetry

The operator setting telemetry_interval_seconds defaults to 2.0 seconds;
0 disables host sampling. Values from 0.5 to 3600 seconds are accepted.
The production coordinator observes each admitted inference and external
compute reservation, including an initial and final sample attempt and
periodic samples. Live status and the terminal journal record contain
resource_telemetry; successful inference responses return the same summary.

    response = client.infer(request)
    print(response.resource_telemetry)
    print(response.provider_timings_ns)

External callers can correlate a reservation ID with status history or the
rotating metadata-only journal. Summaries include sample count/errors,
first/last observed resource samples, observed minimum available memory,
maximum host CPU and swap percentages, and whether sampling closed normally.
The samples are asynchronous observations near work boundaries, not exact
before/after measurements. A short request may end before the first sample.
Extrema are sampled values, not guaranteed physical peaks. The summary is
constant-size; no unbounded time series is retained. A stuck probe cannot
hold the compute slot indefinitely or create unlimited sampler threads.
Incomplete observations are not fabricated; they do not alter admission
decisions or clear a halted coordinator.

All resource samples are explicitly host-scoped. Per-process attribution
(including external child processes and Ollama runner processes) is
unavailable; the coordinator cannot infer it from host measurements.
Provider timings are the raw optional Ollama total_duration, load_duration,
prompt_eval_duration and eval_duration in nanoseconds. Missing or invalid
timing fields are omitted. These timings do not represent resource usage.
The additive v2 resource_telemetry capability describes support, not a
guarantee that every request has a complete sample. Legacy clients and
disabled telemetry retain optional metadata semantics.

Reservation grants include a server monotonic deadline and a unique release token. The client rejects an already-expired grant before entering the workload body. Release requires the token on the original connection; exceptional parent exit shuts down the socket even if inherited by a fork. This is cooperative coordination, not an OS-level lease revocation: a paused or uncooperative process can continue until stopped by its owner, and uncertainty must remain halted.


## Compute reservation lease

Long-running workloads should use the additive protocol-v2 capability
`compute_reservation_lease` and the public immutable `ComputeLease`:

```python
from tris_local_ai import ComputeLease, Configuration
from tris_local_ai.coordinator import CoordinatorClient

client = CoordinatorClient(Configuration.load(), client="training")
with client.reserve_compute_lease("ml-training") as lease:
    assert isinstance(lease, ComputeLease)
    print(lease.request_id, lease.workload, lease.max_seconds)
    print(lease.deadline_monotonic, lease.remaining_seconds(), lease.expired)
    # Start only work that can finish AND join all workers before the deadline.
```

`reserve_compute(workload)` continues to yield a string request ID, and both
APIs share the same negotiation, FIFO, marker and release-token logic.
The lease API requires the new capability on the reservation connection
before submitting work. Older PR #14 coordinators remain usable through
the ID-only API; the lease API rejects them before submitting a reservation.

The deadline is assigned by the coordinator at grant time, not recomputed
from receipt time or the client's configuration. `max_seconds` is the
server-granted maximum duration, not remaining time. The monotonic timestamp
is meaningful only on the same host during the current boot; do not use it
as a calendar timestamp or persisted cross-restart deadline. The lease is a
timing snapshot, not proof of coordinator health or ongoing ownership.
No renewal, heartbeat, worker cancellation or new retry behavior is added.

Applications must choose a shutdown margin, bound each unit of work by its
remaining budget, and stop and join every worker before returning normally.
A deadline check alone cannot interrupt an unbounded model.fit call.
If completion is uncertain, do not assert successful release or retry
automatically. The existing fail-closed recovery contract still applies.
