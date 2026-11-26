# Av2 actor motion state visualization

**“Visualize stable actor identities and camera-compensated ground-relative motion in driving video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_629` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-629) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 15,119 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/pipeline.py#L29):

> Preserve this 5-second driving video, its camera view, resolution, 50 frames at 10 FPS, and the bottom EGO SPEED HUD (the camera vehicle's ground speed in km/h). Use the video up to each current frame and this HUD to estimate visible traffic actors' motion relative to the fixed ground, not relative to the moving camera or their previous screen positions. Overlay each visible actor's current center, ground-relative past trajectory, approximate ground speed in m/s, STOPPED below 0.5 m/s or MOVING otherwise, and facing direction. Assign clip-local IDs 01, 02, ... in first-appearance order; for simultaneous arrivals use left-to-right center order (then top-to-bottom). Cycle colors cyan, orange, magenta, green, yellow, light blue in that ID order. Keep IDs and colors across frames and confidently matched reappearances; repeated colors are distinguished by IDs and gray leader lines. Use the same color for an actor's ID badge, card stripe, center ring and trail. Colors indicate identity only, never class, speed or state. Start history at the first visible frame within this clip and accumulate it to the current frame, not a sliding time window. Compensate camera motion so past ground-relative positions are viewed from the current camera. A stationary actor must not acquire a long trail just because the camera moves. Draw colored lines with a black outline and white-centered history beads, ending at a hollow current-position ring; trails have no arrowheads. Do not use pre-clip or future history, invent hidden positions, or connect across missing/occluded intervals. Do not lengthen near-zero trails; omit those shorter than 8 visible pixels. Show no overlays for fully hidden actors. Keep readable black-backed information cards separate from motion paths, avoiding overlaps; associate each with its numbered actor using a thin gray line. Show facing as a fixed-length white arrow exclusively inside the HDG area of the card: facing is not necessarily the direction of travel, and arrow length does not encode speed. Prefix speed with ~ to indicate an estimate. At first appearance or after an observation gap, show N/A UNKNOWN until consecutive observations support speed; use HDG N/A if facing cannot be resolved. Maintain identities through crossings without merging actors or joining their trails. Include a concise symbol legend. Do not draw 3D boxes or change the underlying scene.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Visualize stable actor identities and camera-compensated ground-relative motion in driving video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay stable identity tracking and camera-motion-compensated, ground-relative motion information on driving video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Argoverse 2 adapter computes motion-state annotations for tracked actors and renders them on the original camera video.

1. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `validate_sample`, `CandidateIneligible`, `candidate_windows`, `start_encoder`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_629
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
| [`--raw-root`](scripts/generate.py#L44) | Optional; source location or input identity |
| [`--output`](scripts/generate.py#L45) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L47) | Optional; limit selected samples |
| [`--inventory`](scripts/generate.py#L50) | Task 629 50-frame read-only candidate inventory |
| [`--raw-uri`](scripts/generate.py#L56) | Optional; source location or input identity |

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
| `WINDOW_FRAMES` | 50 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L24) |
| `FPS` | 10 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L25) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
