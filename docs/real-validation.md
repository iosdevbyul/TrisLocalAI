# Real multi-process acceptance

Use an idle local Ollama server with the requested model already installed.
Stop other inference callers before this test; it does not inspect or terminate them.
Start the coordinator in one terminal with:

    python -m tris_local_ai.coordinator serve

In a second terminal using the same environment and state directory:

    python -m tris_local_ai.validate_multi_process --model gemma4:e2b --output validation.json

Two independent Python subprocesses send structured requests. The parent samples
diagnostics and host resources and checks exclusive lock ownership, successful
responses, FIFO admission order, non-overlapping execution intervals and overlapping
submission intervals. The JSON report contains actual coordinator timestamps,
client results, resource samples, and Ollama residency before/after. Residency
alone does not establish cache reuse. CPU and memory thresholds are not deliberately
exceeded; forced resource pressure, crash recovery and long-running validation
remain separate work. The report is produced when the run reaches evaluation;
preflight or infrastructure exceptions can abort without a report. A killed client
does not cancel active inference. Check coordinator status before repeating a run.

Do not commit local reports containing operational metadata. CI tests the evaluator
with synthetic records, not real inference.
