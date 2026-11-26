# Inference dependencies

`reason/` contains the Omni-Reason model architecture, media conditioning and sampler.
`ltx/` contains the LTX video VAE and Gemma connector dependencies inherited by the model.
LTX code originates from https://github.com/Lightricks/LTX-2 . The retained
`LICENSE-LTX` contains the LTX-2 Community License Agreement. Project-authored
modifications use the project license; third-party portions retain their terms.
See the repository docs/licenses.md. New adapters do not relicense model weights.

Local modifications namespace imports under omni_reason, select inference-only
helpers, and remove the unused training/data-production commands and unused
Neuron attention backend. Optional TP/SP hooks delegate to the separate training
package; CUDA inference has no dependency on that package. Trainium inference
installs its shared parallel helpers from the same source revision. Model tensor names,
single-GPU computation, conditioning,
sampling and decode settings are preserved. This private namespace is not a
separate public API.
