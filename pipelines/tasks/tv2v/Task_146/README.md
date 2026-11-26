# Video action boundary visualization

**“Visualize action intervals as a text-free timeline over the video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_146` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-146) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `2.1.2` |
| Final data inventory | 1,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Visualize action intervals as a text-free timeline over the video.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_146
```

## Task definition

Activate the appropriate action colors at the correct times while preserving the underlying clip. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify action intervals and overlay a text-free timeline whose colors activate with the current action.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source adapter loads complete videos and interval annotations. An explicit action-to-color mapping drives prompt and timeline rendering; decoded frame counts and interval bounds are checked before output acceptance.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task_146 deterministic complete-video generation. — `validate_frame_count_alignment`, `validate_decoded_interval_bounds`, `Task146Pipeline`, `download_raw` |
| [src/pipeline/source.py](src/pipeline/source.py) | Task_146 manifest, annotation, and archive access. — `download_s3`, `load_video_ids`, `load_annotations`, `video_members` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic complete-video action timeline rendering. — `allocate_rows`, `transcode`, `render` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_146 configuration. |
| [src/pipeline/mapping.py](src/pipeline/mapping.py) | Exact action-to-color mapping for Task_146 prompts, metadata, and rendering. — `action_color_rgb`, `action_color_mapping`, `mapped_prompt`, `validate_mapped_prompt` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_146`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-ids` | Prepared input, model or cache location required by this implementation |
| `--manifest` | Task-specific source/selection identity file |
| `--output` | Destination for samples or a generation record |
| `--download-raw` | See the argument declaration for its exact accepted value |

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
