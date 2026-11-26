# Source packaging records

**“Check source provenance and delivered-file identities when assembling or exporting code.”**

User-facing indexes live with their modules: [data](../../../data/README.md),
[benchmark](../../../benchmark/README.md), [pipelines](../../../pipelines/README.md)
and [experiments](../../../experiments/README.md).

| Index | Contents |
| --- | --- |
| `source-files.jsonl` | Original source identities plus the selected release-template paths and hashes |
| `delivery-files.jsonl` | Current delivered-file hashes, including optional source resources |
| `dependency-review.json` | Recorded dependency inspection scope |
| `2026-11-16-model-inference.json` | Paired CUDA instruction-reuse measurements and installed-package acceptance for version 1.0.0 |
| `2026-11-16-model-compute.json` | Model-internal reuse, optional prefix/compiled modes, measured quality differences and installed CUDA acceptance |
| `2026-11-17-model-backends.json` | Installed Trainium 1/2/4/8/16-chip and CUDA acceptance, runtime identities and historical-output checks |

Original source identity fields retain their recorded values. Selected-template
paths and hashes follow the current layout; changed release templates retain
their pre-layout hash as well. A generated delivery manifest describes the
current source revision, rather than changing an existing S3 archive's identity.
Regenerate it from all tracked files and the optional resource inventory when
assembling a source release, excluding the manifest itself. Standalone archives
regenerate their own checksums after navigation rewrites. Original source
identities remain unchanged.

2026-11-16: inference measurements cover 25/49/97-frame robot and reference
examples in resident and CPU-offload modes. They preserve the model weights and
sampling settings; they do not update paper benchmark scores.

2026-11-16: compute optimization evidence separates warm model sampling from
end-to-end latency. Default reuse is exact in the tested pairs; optional fast
modes change numerical outputs and require task-specific evaluation.

The model backend measurements cover Trainium inference and the E.2 measurement
entry. Installation checks are separate from the fixed paper statistics and
task-success results. Both backends use the same verified model assets through
the source installation described in the [model guide](../../../model/README.md).
