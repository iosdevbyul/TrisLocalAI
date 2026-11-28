# Resource admission

The default coordinator samples host available memory, CPU utilization and swap utilization
with psutil before starting each inference. Initial thresholds are 1 GiB available memory,
90 percent CPU and 90 percent swap utilization. These are configurable starting points,
not calibrated safety guarantees. A blocked request remains at the FIFO head until
resources recover or its queue deadline expires. Sampling failures represented by OSError
use bounded exponential backoff before dispatch. No inference is retried after dispatch,
including timeouts, HTTP errors and unknown outcomes.

The gate samples rather than reserves system resources. It cannot cap independent
processes or guarantee against memory pressure after dispatch. Swap utilization alone
is not a measure of active swapping. Target-host tuning and actual Ollama validation
are required. No forced model unload or process termination is introduced.
