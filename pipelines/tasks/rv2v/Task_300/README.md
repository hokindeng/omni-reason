# Visor egocentric entity mask and label overlay

**“Overlay tracked entity masks and names on egocentric video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_300` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-300) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.0.0` |
| Final data inventory | 28,414 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Overlay tracked entity masks and names on egocentric video.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_300
```

## Task definition

Follow the requested entities over time while preserving the underlying video and consistent entity labels. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay temporally tracked semitransparent segmentation masks and text labels for the specified entities on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VISOR adapter validates source annotations and builds candidate windows. It extracts RGB frames at their official timing, rasterizes entity masks, assigns a stable palette and labels, and encodes the paired videos with reference assets.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic Task 300 five-part RV2V generation. — `Task300Pipeline`, `validate_task_sample`, `generate_one`, `run` |
| [src/pipeline/media.py](src/pipeline/media.py) | Official-timing RGB extraction, Task 300 rendering, and lossless encoding. — `extract_window`, `render_target_frames`, `encode`, `video_metadata` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic VISOR mask and semantic-name overlay rendering. — `RenderedLabel`, `RenderedFrame`, `class_color`, `build_entity_palette` |
| [src/pipeline/candidates.py](src/pipeline/candidates.py) | Deterministic Task 300 source validation and candidate-manifest construction. — `SourceAsset`, `SourceRecord`, `Candidate`, `load_source_inventory` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen task-wide definition constants for Task 300. — `ordered_entity_names`, `build_prompt`, `nominal_fps` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_300`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-inventory` (required) | Task-specific source/selection identity file |
| `--candidate-manifest` (required) | Task-specific source/selection identity file |
| `--raw-cache` (required) | Prepared input, model or cache location required by this implementation |
| `--output` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--download-raw` | See the argument declaration for its exact accepted value |
| `--s3-output-prefix` | Destination for samples or a generation record |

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

Reference paths declared by this source: `reference/entity_palette.json`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
