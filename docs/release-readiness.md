# Release readiness

The actual Intel Mac acceptance at commit a0a2f2c passed 10 rounds and
20 structured inference requests in 536 seconds, plus separate two-process
acceptance, clean restart and idle SIGKILL recovery. This is baseline evidence
only, not evidence for later revisions or 24-hour stability.

## Shared configuration

Optional config.toml under the same private state directory as the socket.
Example:

    model = "gemma4:e2b"
    request_timeout = 300
    queue_timeout = 1800
    max_cpu_percent = 90
    max_swap_percent = 90
    macos_high_swap_min_available_bytes = 3221225472
    journal_max_bytes = 10485760
    journal_backups = 3

Unknown keys and invalid types fail closed. Configuration.load() reads the
file; explicit Configuration(...) retains constructor defaults. Restart
the coordinator after edits; clients must use matching timeout configuration.
No change to socket protocol or automatic inference retries.

## Retention

Journal rotation runs before appending a record, keeping three numbered
backups by default; one oversized record may exceed the configured limit.
Oldest backups are replaced. Archive evidence separately if required.
Launchd stdout/stderr cannot safely be renamed while open. After stopping
the service, use tris-local-ai-service rotate-logs to retain one previous
generation. Service log rotation is manual, not periodic.

## Upgrade and acceptance

Pause all callers and check live requests are empty. Stop the service,
pull the approved main revision, install with .venv/bin/python -m pip install .
and start the existing agent. No reinstall of the agent is needed if the
checkout and state paths are unchanged. Never clear an unclean marker
without verifying Ollama idle.

Run health and multi-process validation with a fresh output filename.
Inspect admission reasons and warning counts. Run soak with a fresh
directory. For a 24-hour trial, repeat bounded soak runs under supervision,
or use 100 rounds with 900 seconds between rounds (approximately 25 hours
plus inference). Do not run other callers during this isolated test.

Before tagging 1.0.0, verify active-inference failure handling in an
isolated environment, actual application integration, and target-host
resource behavior. A failed or interrupted inference must never be
automatically replayed. A loaded Ollama model does not prove idle.
No release tag is created by this change.

## Isolated active-dispatch crash acceptance

Run tris-local-ai-fault-validate --output fault-validation.json. The harness
creates its own short temporary Unix socket path and starts a controlled fake
engine in a child coordinator. It observes dispatch, kills only that child,
checks the client receives an uncertain outcome, verifies restart rejection,
then acknowledges recovery because the fake engine died with the child.
A fresh request must succeed without replaying the original. CI runs this
same process-level test. It never contacts Ollama or the installed service.

This is not a real Ollama active-crash test. In production Ollama can continue
inference after its client dies. Recovery still requires independent operator
confirmation that the external engine is idle.

## Release gates

- All CI jobs successful on the candidate commit.
- Target Intel Mac upgrade, health, real two-client acceptance and soak pass.
- Isolated active-dispatch fault acceptance passes.
- Real application client integration and uncertain-outcome handling checked.
- Extended operation and actual resource limits reviewed; baseline 9-minute
  soak is not sufficient evidence for an unattended 24-hour deployment.
- Explicit release approval, then version bump, CI, immutable tag and release.

## External compute acceptance and recovery

Before shutdown, upgrade or rollback, pause all callers and confirm both the
live queue and external workloads (including descendants) are idle. The
reservation marker is created before the grant is sent and removed only on
explicit acknowledged completion. The server does not infer completion from
PID disappearance, timeout or disconnect. A crash during an active external
reservation requires independent operator verification of both Ollama and
external compute before recovery:

    tris-local-ai recover --confirm-ollama-idle --confirm-external-compute-idle

Never run this command just because a timeout elapsed. Do not downgrade across
an unresolved marker. The coordinator cannot stop or observe arbitrary
external workers; recovery confirmation is a trusted operator assertion.

The initial exclusive policy prevents overlap only for cooperating clients.
Real target-host validation with bounded external work, concurrent inference,
normal release, and isolated failure/recovery is required before enabling it
in production. Existing inference-only clients remain supported.

## Model identity acceptance

Use a complete digest from Ollama's /api/tags and explicitly require model
identity in a real chat request. Verify returned digest/version and journal
metadata. Try a different valid digest and confirm zero chat dispatches and
a healthy coordinator. Never change or pull a model during active production
work to simulate post-dispatch mismatch; use the fake transport tests.
A pinned operator configuration requires a coordinated restart.

## Execution deadline acceptance

Use fake-engine tests for active timeout, a late successful engine return, and
queued inference/external reservation rejection. Do not deliberately time out
a live production inference merely to verify this path. On the target host,
verify a successful bounded request and its diagnostic limit. Timeout does
not prove Ollama stopped. Recover only after independently verifying idle work.

## Resource telemetry acceptance

For a successful real inference and an external compute reservation, inspect
resource_telemetry in status history and the journal; match the request ID.
Check scope=host, sample counts/errors, observed extrema, and closed status.
Verify provider timing units and missing-field handling. On a target host
with high swap, inspect telemetry during bounded workloads before increasing
concurrency or resource ceilings. Samples are not peak guarantees and cannot
prove per-process attribution or safe 24/7 operation.


## Compute lease acceptance

Use reserve_compute_lease for a bounded workload on the target host. Verify
the capability, lease request ID, server-issued max_seconds and monotonic
deadline; observe the remaining budget decrease. Confirm the same FIFO and
explicit release behavior and that the legacy ID-only API still works.
Use isolated fake-engine tests for invalid or missing timing metadata,
unsupported capability and expired grants; never deliberately expire a
production workload. An application still must budget its own shutdown
margin and join all worker descendants before release. Successful lease
timing checks do not prove the workload can always be stopped in time.
