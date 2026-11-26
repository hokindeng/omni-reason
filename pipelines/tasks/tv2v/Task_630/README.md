# AV2 RGB to dynamic LiDAR geometry

**“Convert driving RGB video to synchronized sparse LiDAR geometry and actor-motion visualization.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_630` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-630) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 17,832 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/pipeline.py#L27):

> Transform this 5-second, 50-frame driving video into a synchronized sparse 3D geometry video. For each RGB frame, output a black frame containing only sensor-measured LiDAR dots that line up with the same visible roads, curbs, buildings, vehicles, and other surfaces. Follow the legend embedded in the Input HUD: color each dot by camera distance on the same fixed 1-to-80-meter TURBO scale, from purple/blue nearby through green/yellow to orange/red far away. Keep ordinary static returns as plain depth-colored dots. For a moving traffic actor, place a magenta halo around its real depth-colored dots and draw a short cyan arrow in its measured direction of motion. Preserve all 50 frames, the exact camera viewpoint, resolution, order, and 10 FPS timing. Keep the output genuinely sparse: never invent dots, fill gaps or surfaces, interpolate missing measurements, or create a dense depth map.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert driving RGB video to synchronized sparse LiDAR geometry and actor-motion visualization. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert driving RGB video into synchronized sparse-depth points and indicate traffic participants' motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Argoverse 2 adapter uses paired LiDAR and cuboid geometry, selects points associated with actors and renders the sparse dynamic-geometry view.

1. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `CandidateIneligible`, `validate_sample`, `candidate_windows`, `start_encoder`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_630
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
| [`--raw-root`](scripts/generate.py#L43) | Optional; source location or input identity |
| [`--output`](scripts/generate.py#L44) | Optional; local destination |
| [`--inventory`](scripts/generate.py#L45) | Optional; prepared source/index selection |
| [`--raw-uri`](scripts/generate.py#L46) | Optional; source location or input identity |
| [`--num-samples`](scripts/generate.py#L48) | Optional; limit selected samples |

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
| `WINDOW_FRAMES` | 50 | [scripts/build_candidate_inventory.py](scripts/build_candidate_inventory.py#L22) |
| `WINDOW_FRAMES` | 50 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L23) |
| `FPS` | 10 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L24) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
