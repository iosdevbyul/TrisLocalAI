# Architecture

TrisLocalAI is an independent Python package. Consumer repositories are not modified until real integration acceptance.

## Target architecture
A single local coordinator service owns Ollama inference and lifecycle operations. Clients in separate Python processes and virtual environments submit requests through local IPC. A POSIX process lock prevents duplicate coordinators. Shared state must be independent of the consumer working directory. Use a private per-user runtime directory and local-only transport.

RequestQueue must provide bounded FIFO admission, cancellation, observable wait times, and recovery semantics. A busy model is a queue condition, not an inference failure. Queue and execution deadlines are separate. Default concurrency is one. ModelLifecycleManager alone controls keep-alive and explicit unload; consumers never unload models. RetryPolicy must distinguish transient failures from ambiguous in-flight requests; do not blindly retry an inference whose completion is unknown. ResourceManager monitors system memory, swap and CPU, and controls admission with configurable limits. It cannot control external training processes unless they cooperate. Diagnostics must exclude prompts and response contents by default.

OllamaClient is a transport adapter; an engine interface isolates provider-specific code. No model downloads, server termination, or global configuration changes on import.

## Delivery gates
1. Package foundation and CI.
2. Real Ollama adapter, typed requests and errors, mock transport tests.
3. Shared coordinator, durable queue state, process locking and crash recovery.
4. Lifecycle, admission control, retries, diagnostics.
5. Real two-process Gemma4 tests on the target Intel Mac, including timeout and crash recovery and long-running soak.
6. Versioned release and separately reviewed consumer migrations.

The foundation does not implement inference or cross-process coordination yet. CI does not substitute for actual Ollama validation.
