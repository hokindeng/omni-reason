# First frame query point trajectory visualization

**“Track the surface point indicated in the first frame and show its visible position and short trail.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_639` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`); Robotics and embodied agents (`ROB`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-639) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | PointOdyssey v1.2 |
| Final data inventory | 1,728 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L15):

> Track the surface point indicated by the ring in the first frame through the entire video. Return the same scene, framing, frame order, and timing with a small cyan marker and short trajectory trail at that point in every frame where it is visible; hide the marker while the point is occluded or outside the view, and restore the same point when it becomes visible again.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Track the surface point indicated in the first frame and show its visible position and short trail. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Track the same surface point circled in the first frame throughout the video, overlaying its position and short trajectory according to visibility.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The PointOdyssey adapter uses the released point trajectories and visibility labels to construct the marker and trail overlays on the original frames.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Candidate`, `Selection`, `discover_candidates`, `read_selection_file`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_639
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--raw-root`](scripts/generate.py#L24) | Required; source location or input identity |
| [`--output-dir`](scripts/generate.py#L25) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L27) | Optional; limit selected samples |
| [`--selection-file`](scripts/generate.py#L28) | Optional; prepared source/index selection |
| [`--raw-s3-uri`](scripts/generate.py#L29) | Optional; source location or input identity |

Original production paths may require pinned source versions, a clean exported code revision and access to the declared storage. Use the [template tutorial](../../../templates/README.md) to define a new task using your own material.

## Output and configuration

The formal sample layout is:

```text
<sample-id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Selected fixed constants from the implementation (different source branches may have different contracts):

| Constant | Value | Definition |
| --- | --- | --- |
| `WIDTH` | 960 | [src/pipeline/config.py](src/pipeline/config.py#L7) |
| `HEIGHT` | 540 | [src/pipeline/config.py](src/pipeline/config.py#L8) |
| `FPS` | 24.0 | [src/pipeline/config.py](src/pipeline/config.py#L9) |
| `WINDOW_FRAMES` | 240 | [src/pipeline/config.py](src/pipeline/config.py#L10) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
