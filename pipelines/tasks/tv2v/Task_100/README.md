# Camera ego motion trajectory visualization

**“Visualize the camera's cumulative motion in the first-frame right-forward plane.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_100` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Built and spatial environments (`BUI`); Robotics and embodied agents (`ROB`); Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-100) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `1.3.0` |
| Final data inventory | 100 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Visualize the camera's measured motion projected onto the first-frame camera right-forward plane as a growing 2D trajectory on a standalone dark canvas. Use the same physical scale of 400 pixels per metre for every clip. Plot camera-right horizontally and camera-forward vertically, draw the accumulated path in cyan, and mark the current position in yellow.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_100
```

## Task definition

Keep the trajectory anchored to the initial camera frame and aligned with the observed motion. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Represent the camera's own motion as a cumulative 2D trajectory in the first frame's right-forward plane.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The TUM RGB/pose adapter associates timestamps and projects camera motion into the fixed initial coordinate frame. The pipeline packages source video and trajectory rendering with bound source/sampling contracts.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Formal Raw-to-four-file pipeline for Task 100. — `TaskPipeline`, `s3`, `run` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task 100 immutable task, source, sampling, and rendering contract. — `SourceSpec`, `S3ObjectSpec`, `DroidSourceSpec`, `load_droid_roster` |
| [src/pipeline/generate.py](src/pipeline/generate.py) | Deterministic TUM timestamp association and trajectory rendering. — `TimedPath`, `Pose`, `AssociatedFrame`, `Candidate` |
| [scripts/generate.py](scripts/generate.py) | `positive_int` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_100`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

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

Media constants declared by this source: `FPS: 10`, `WIDTH: 640`, `HEIGHT: 480`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_droid_adapter.py](tests/test_droid_adapter.py). Their scope includes selects one metric fixed scale window; rejects fixed scale overflow. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
