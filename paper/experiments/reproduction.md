# Reproducibility notes

These notes accompany the paper's training and evaluation appendices. Exact
run and checkpoint identities are in [index.json](index.json); video identities
and generation settings accompany the [recorded outputs](../inference/README.md).

## Initialization and training

The recovered initialization conversion maps 1,403 native tensors. A subsequent
initialization step added 54 pretrained Prompt-AdaLN tensors. The companion
base used for those additions and frozen encoding components matches the
official LTX-2.3 22B dev asset identified in the paper. Four structural encoding
tables and text-padding registers are additional model tensors.

Recovered conversion code and early checkpoint names/shapes agree. The original
conversion invocation and complete input/output hashes have not been recovered;
structural agreement does not establish tensor-by-tensor numerical equivalence.
The zero-update Base adds five zero tensors for the structural tables and
padding registers, so its file identity differs from the initial native weights.

The [training sources](training/README.md) retain configuration and continuation
records. They do not recover the exact encoded training corpus, sampled manifest
or optimizer/RNG state. The model download supplies inference components,
independently of these historical files.

## Evaluation identities and limits

The frozen task definitions are Task-SOT v2.1.0; the underlying sample records
use bench v1.4.0 / bench-v0005. The released view manifests resolve these records
to accessible packages. The recorded Judge API alias was
`global.openai.gpt-6-astra`; a finer provider model revision was not recovered.
The Judge implementation revision is recorded per run in the experiment index.

Main model outputs, saved judgments and sample identities are linked by
experiment and task. For historical closed-model Mini requests, retained source
mappings support input correspondence, but temporary provider paths do not
independently prove the exact transmitted bytes.

LTX-2.3 Base uses the common V2V interface. Dev and Extend each retain one Full
reasoning task without a determined outcome; only confirmed task passes count.
The Dev/Extend names are the recorded experiment labels, not a claim that all
official interfaces or weight variants were evaluated. Some baseline records
lack complete runtime metadata; the fixed output manifests preserve video
identities without filling in missing history.

## External implementations

| Component | Repository | Recorded revision |
| --- | --- | --- |
| V2VBench | [awesome-diffusion-v2v](https://github.com/wenhao728/awesome-diffusion-v2v) | `f03c480ff0d6c07d27563a60fb177daf4b2a0295` |
| VACE inputs | [VACE](https://github.com/ali-vilab/VACE) | `48eb44f1c4be87cc65a98bff985a26976841e9f3` |
| VBench metrics | [VBench](https://github.com/Vchitect/VBench) | `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490` |
| Upstream video runtime | [LTX-2](https://github.com/Lightricks/LTX-2) | `7df34dfa83e48a21ea2db4cf8df77bab7e7328e8` |

These are recorded experiment versions, not recommendations to use a current
upstream HEAD. External results preserve their own candidate sets, exclusions
and reduction rules. The [reproduction command](../results/README.md) verifies
the saved scalar reductions; it does not rerun these models or metrics.
