# Resource admission

Before dispatch, sample available memory, CPU and swap with psutil. Defaults:
1 GiB minimum available memory, 90% maximum CPU and 90% swap. On macOS only,
swap above 90% is a warning rather than a block when available memory is at
least 3 GiB (and meets the configured minimum). Below that headroom high swap
still blocks. CPU and minimum memory gates remain mandatory on every platform.
Other platforms retain the strict swap gate.

This macOS exception is a provisional heuristic, not a measurement of memory
pressure or active page-outs. Dynamic swap capacity can make occupancy high even
with several GiB available. The 3 GiB threshold is an engineering starting point
motivated by the target-host observations, not a calibrated model requirement.

Status and terminal journal records include admission_reasons (latest poll),
admission_warnings, admission_block_counts (number of blocked polls per reason,
not duration) and admission_last_resources. A cleared reason does not erase
its historical count. Existing wait_seconds includes FIFO and resource delays.

Blocked FIFO head waits until conditions recover or its deadline expires.
Resource probe OSError uses bounded backoff. No inference is retried after
dispatch. The gate samples rather than reserves memory, cannot guarantee
future resource availability, and never unloads models or kills processes.
Actual target-host revalidation is required before production use.

## External compute and runner policy

External work uses the same admission gate and FIFO as inference. The exclusive
reservation prevents cooperating workload overlap but does not reserve bytes
or evict an idle Ollama model. Operator-configured ollama_num_thread and
ollama_num_gpu are forwarded to Ollama without altering generation settings.
No defaults are imposed until the existing workload configuration is known.
Clients assert expected settings through the negotiated execution_policy
capability; a mismatch is rejected before queueing. These options are not an
OS-level CPU/GPU limit and do not establish actual runner resource use.

### Observation versus admission

Telemetry is observational and separate from ResourceManager.assess. Each
admitted work slot can collect bounded host-wide samples and their extrema.
Sampling errors never grant work, revoke a reservation, or establish that
uncertain work has stopped. Host CPU, memory and swap include unrelated
processes; they must not be attributed to training or inference alone.
No per-process CPU/GPU/RSS claim is made. Provider durations are optional
Ollama measurements in nanoseconds; queue/execution durations remain
coordinator measurements.
