# Ball tracking

**“Track the ball in sports video with a moving red circle.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_14` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-14) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.0.2` |
| Final data inventory | 185 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Track the tennis ball through the clip. Produce the same frame-aligned video with a red circle centered at its current or temporally inferred position while it remains in frame, including frames where it is difficult to identify or occluded. Draw no circle once no ball position exists. Preserve every other visible element, frame, and timing relationship.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_14
```

## Task definition

Keep the original clip intact and omit a marker when the ball is unannotated or occluded. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Track the tennis ball across frames and mark its position with a following red circle while preserving the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The task includes source-specific TrackNet and OpenTTGames adapters. Natural clip/rally windows and published ball coordinates determine the rendered red-circle target; archive access and batch paths preserve deterministic sample order.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `natural_key`, `FrameAnnotation`, `Candidate`, `DatasetArchive` |
| [src/pipeline/render.py](src/pipeline/render.py) | Task_14 Ball Tracking — raw -> final V2V renderer (OpenTTGames). — `load_markup`, `find_rallies`, `extract_frames`, `encode` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig` |
| [src/pipeline/legacy_batch.py](src/pipeline/legacy_batch.py) | `build_worklist`, `dst_exists`, `put`, `render_job` |
| [src/pipeline/s3_zip.py](src/pipeline/s3_zip.py) | Seekable, bounded-cache reader for ZIP archives stored in S3. — `S3RangeReader`, `reader_for_uri`, `readable`, `seekable` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_14`. Its original location settings are `__OMNI_REPORT_BASE_URL__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` | Local root or exact-head Task 14 PR 89 validation s3:// prefix |
| `--dataset-root` | Optional extracted TrackNet root for local checks |
| `--dataset-uri` | See the argument declaration for its exact accepted value |
| `--num-samples` | Generate the first N eligible candidates; existing valid IDs are skipped |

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
