# Video frame interpolation

**“Increase video frame rate fourfold by filling intermediate frames.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_134` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Temporal Gaps & Object Completion (`R3`) |
| Observed scene domains | Human activities and interaction (`HUM`); Object-centric and product scenes (`OBJ`); Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-134) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | X4K1000FPS X-TRAIN |
| Pipeline version | `1.1.0` |
| Final data inventory | 4,408 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Increase the frame rate of this video four times by synthesizing the missing intermediate frames, preserving the appearance, geometry, and motion of the original scene.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_134
```

## Task definition

Preserve appearance, geometry and motion while keeping the observed frames at their intended temporal positions. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Synthesize intermediate frames to increase frame rate fourfold while preserving the scene's appearance, geometry and motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A fixed source inventory defines dense frame windows and their low-frame-rate conditioning. Generation renders the temporally subsampled input and corresponding dense target, then validates the paired media and sample metadata.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `GenerationResult`, `TaskPipeline`, `to_json`, `selected` |
| [src/pipeline/source.py](src/pipeline/source.py) | `Candidate`, `SourceInventory`, `load_source_inventory`, `validate_source_file` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [src/pipeline/s3_store.py](src/pipeline/s3_store.py) | `ObjectRecord`, `split_s3_uri`, `file_sha256`, `S3Store` |
| [src/pipeline/sample_io.py](src/pipeline/sample_io.py) | `canonical_metadata_bytes`, `validate_sample`, `write_sample` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_134`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--source-inventory` (required) | Task-specific source/selection identity file |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--audit-output` | Destination for samples or a generation record |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
