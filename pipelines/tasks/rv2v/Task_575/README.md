# Vipseg temporally consistent video panoptic segmentation

**“Produce temporally consistent panoptic segmentation using the supplied object and background references.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_575` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`); Medicine and life sciences (`MED`); Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-575) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 3,137 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Produce temporally consistent panoptic segmentation using the supplied object and background references.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_575
```

## Task definition

Keep track identities and their assigned colors stable across frames, including newly appearing entities. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use reference-specified object and background labels to convert the original video into panoptic segmentation with consistent identities across frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VIPSeg construction builds explicit color and coarse-identity references for visible tracks. Rendering uses stable identities; independent palette and reference audits check first appearances, spatial grounding and reference coverage.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Checksum-bound native panoptic conversion with strict resumable publishing. — `code_snapshot`, `producing_commit`, `runtime_record`, `source_frames` |
| [src/pipeline/source.py](src/pipeline/source.py) | Pinned archive inventory; no network, source rewrites or label invention. — `canonical`, `write_new_json`, `source_group`, `select_candidates` |
| [src/pipeline/audit_reference.py](src/pipeline/audit_reference.py) | Independent coverage, spatial grounding, and RGB audit of JSON model inputs. — `verify_reference` |
| [src/pipeline/color_reference.py](src/pipeline/color_reference.py) | Explicit textual color and coarse identity conditioning for every visible track. — `validate_color_reference`, `reference_bytes`, `reference_asset`, `reference_id` |
| [src/pipeline/audit_palette.py](src/pipeline/audit_palette.py) | Independent first-appearance oracle and source-ID permutation challenge. — `verify_palette` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_575`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--inventory` | Task-specific source/selection identity file |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-id` | Prepared input, model or cache location required by this implementation |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
  reference/            Task-specific conditioning assets
```

Reference paths declared by this source: `reference/color_map.json`.

Media constants declared by this source: `FPS: 5`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_color_reference.py](tests/test_color_reference.py), [tests/test_contract.py](tests/test_contract.py), [tests/test_source_errata.py](tests/test_source_errata.py). Their scope includes late arrivals and reappearance have all visible frame locations; overlapping bounding boxes still have distinct region points; diagonal boundary is not interior; source group keeps underscores. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
