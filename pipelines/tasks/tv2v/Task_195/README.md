# Subject auto reframe

**“Crop and resize the region indicated by a moving cyan guide box.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_195` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Sports and exercise (`SPT`); Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-195) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | GOT-10k |
| Pipeline version | `0.3.0` |
| Final data inventory | 10,990 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> The cyan square in the input video marks the exact region to use for the target. Output the visual content inside that moving square as a 512-by-512 video, without the guide itself. Preserve the timing and scene content, follow the guide smoothly, hold the framing steady if the main subject briefly disappears, and do not alter anything except cropping and resizing.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_195
```

## Task definition

Remove the guide from the output while preserving the framed subject, original content and timing. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Dynamically crop and resize the area inside the cyan square, removing the guide while preserving the original content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The GOT-10k adapter reads track sequences and exclusions. A derived crop trajectory and subject-framing checks determine the guide shown in the input and the corresponding clean reframed target.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `TaskPipeline`, `inventory`, `inventory_report`, `select` |
| [src/pipeline/source.py](src/pipeline/source.py) | `SequenceRecord`, `Candidate`, `Exclusion`, `load_sequence` |
| [src/pipeline/media.py](src/pipeline/media.py) | `VideoFacts`, `ffmpeg_version`, `probe_video`, `require_video_facts` |
| [src/pipeline/config.py](src/pipeline/config.py) | `canonical_generation_config`, `PipelineConfig` |
| [src/pipeline/trajectory.py](src/pipeline/trajectory.py) | `Box`, `CropWindow`, `SubjectFramingMetrics`, `minimum_crop_side` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_195`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Extracted GOT-10k root containing train/ and val/ |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--allow-fixture-source` | Permit non-official train/val sequence counts for local tests only |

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
