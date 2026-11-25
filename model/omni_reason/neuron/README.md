# Trainium inference implementation

Standalone and resident CPU conditioning share the independent
media-window contract with CUDA. Legacy cases preserve their original lengths
and zero starts. Window selection leaves weights, sampling and attention unchanged.

The Model module owns Trainium inference. The CLI and Engine
use explicit allocations of one, two, four, eight or sixteen physical Trainium2
chips. See [the installation guide](../../trainium.md) for the tested environment,
supported inputs and the output-fidelity results for context parallelism.

The CLI and persistent Engine share CPU conditioning, TP4 model sampling and CPU
VAE decoding. Shared helpers in `omni_reason.parallel` and `omni_reason.weights`
provide TP modules and sharded weight loading for inference and training.
CUDA/Neuron environments stay separate. Platform adapts its own job protocol to the Engine;
the same engine also runs independently.

See [model layout](../../README.md#code-layout) for shared and backend-specific
responsibilities. Model weights and component notices retain their release identities.

Persistent workers exchange idle heartbeats without running the model. Use
`Engine.check_health()` before accepting work; both the sampler and CPU
conditioning processes must be alive. Request waits perform the same checks,
so an old readiness file cannot mask an exited child process.

