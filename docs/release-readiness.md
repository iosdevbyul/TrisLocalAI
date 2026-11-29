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
