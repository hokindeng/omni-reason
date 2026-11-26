# Slam loop closure detection

**“Detect whether the end of a continuous video revisits an earlier place and show matching evidence.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_184` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-184) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.1.0` |
| Final data inventory | 1,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Detect loop closure in this single, chronological camera video. Keep the original footage, frame order, geometry, and timing unchanged. If the view near the end has recognizable visual overlap with a place shown earlier in the same video, add a green border and a LOOP CLOSURE banner, plus a top-right thumbnail copied from the matched earlier frame. If the view near the end has no visually overlapping earlier place, add a red border and a NO LOOP banner. Do not split the frame or introduce a second input video.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_184
```

## Task definition

Keep the original sequence while indicating the loop-closure judgment and the relevant earlier views. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Detect place overlap between a video's final segment and earlier frames, marking the loop-closure decision and matching evidence on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The pipeline associates source frames and poses, constructs continuous candidates and uses pose/appearance evidence for loop-closure cases. It renders a paired judgment/evidence visualization bound to the original temporal window.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic continuous-video SLAM loop-closure pipeline. — `FrameRecord`, `SourceSequence`, `Candidate`, `quaternion_angle` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_184 behavior and source constants. |
| [scripts/generate.py](scripts/generate.py) | Canonical Task_184 generation entry point. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_184`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--work-root` (required) | Prepared input, model or cache location required by this implementation |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--skip-raw-sha256` | See the argument declaration for its exact accepted value |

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

Media constants declared by this source: `WIDTH: 640`, `HEIGHT: 480`, `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/__init__.py](tests/__init__.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes prompt defines one continuous input; positive indices put event at frozen output index. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
