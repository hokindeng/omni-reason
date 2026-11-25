# Hugging Face cards

**“Maintain the HF model card alongside its matching GitHub guide.”**

The project organization is [Omni-Reason](https://huggingface.co/Omni-Reason).
Hugging Face hosts the model only. Data and Benchmark live on
[Platform](https://platform.omni-reason.com/data). This directory holds the card source for:

| Repository | Card source | Hosted content |
| --- | --- | --- |
| `Omni-Reason/Omni-Reason-1` | [Model](omni-reason-1/README.md) | Complete runtime assets, example inputs and a concise model guide |

Individual publication status is listed in [downloads](../../../docs/downloads.md#hugging-face).
The card uses absolute GitHub links so its tutorials continue to work when
viewed on Hugging Face, and points to the [terminal installation guide](../../../docs/cli.md)
for the shared command and optional components.

Theme-specific media use HF's page theme classes, so choosing Light or Dark on
HF works independently of the operating-system theme. GitHub uses its own
themed-picture renderer; do not assume the two platforms render identical HTML.
The same showcase manifest owns both platform presentations. Native transparent
videos have an MP4 alternative; browser decoding support does not guarantee
alpha compositing. Verify the actual main card after publishing media changes.
