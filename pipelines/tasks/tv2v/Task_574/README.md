# Virtual KITTI 2 monocular world motion magnitude heatmap

**“Compensate camera motion and visualize visible-surface ground-relative speed as a heatmap.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_574` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-574) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 199 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Generate a dense heatmap of each visible surface point's ground-relative 3D displacement between consecutive observed frames, compensating for camera translation and rotation. Produce 80 Target frames for the 81 Input frames; Target frame t describes Input t to t+1, not motion beyond the clip. Use one fixed magnitude-to-RGB map in metres per native frame interval: 0=(18,55,151), 0.1=(24,190,218), 0.3=(249,220,77), 0.6=(249,122,38), 1.0=(217,33,50). Interpolate linearly between nodes, round to integer RGB, show displacement at or below 0.01 m as zero-motion blue, and clamp values at or above 1.0 m to red. Show sky and unavailable ground truth as dark gray (48,55,64). Preserve the 1242-by-375 image geometry and replicate the bottom row for a 1242-by-376 canvas. Return only the heatmap video, without text, arrows, grid points or original-image blending; do not normalize colors by frame.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Compensate camera motion and visualize visible-surface ground-relative speed as a heatmap. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Compensate for camera motion and visualize visible surfaces' ground-relative motion magnitude as a synchronized heatmap.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The native-geometry transform derives the surface-motion visualization and checks decoded color output under the task's fixed representation.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `candidates`, `curate_candidates`, `select_validation`, `select_records`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_574
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--raw-dir`](scripts/generate.py#L30) | Optional; source location or input identity |
| [`--output`](scripts/generate.py#L35) | Optional; local destination |
| [`--selection`](scripts/generate.py#L44) | Optional; choices: ['validation', 'all'] |
| [`--num-samples`](scripts/generate.py#L45) | Optional; limit selected samples |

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

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
