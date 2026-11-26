# Human motion to ground reaction force visualization

**“Visualize each foot's ground-reaction force direction and relative magnitude in a human-motion video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_614` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Annotation Rendering & Spatiotemporal Alignment (`X3`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-614) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | AddBiomechanics Core Dataset 1.0 |
| Final data inventory | 3,600 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L26):

> Preserve the subject's kinematics, frame order, camera, and timing. For each frame, visualize the measured ground-reaction force at the left and right foot centers of pressure. Use orange for the right foot and blue for the left foot; arrow direction represents the 3D force direction and arrow length represents force magnitude normalized by body weight. Show the current magnitude in BW and draw no arrow when a foot is not in contact. Return a frame-aligned 512x512 H.264/yuv420p video at 30 fps with exactly 60 frames.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Visualize each foot's ground-reaction force direction and relative magnitude in a human-motion video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay ground-reaction-force directions and relative strengths for both feet consistent with their contact and movement.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The AddBiomechanics adapter reads immutable B3D data, renders kinematics and measured force vectors in a shared view, and checks the paired media without cloud operations.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py). Entry points include `validate`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `GenerateOptions`, `load_manifest`, `_safe_source_path`, `_render_frames`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_614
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
| [`--manifest`](scripts/generate.py#L33) | Required; prepared source/index selection |
| [`--raw-root`](scripts/generate.py#L34) | Required; source location or input identity |
| [`--output-root`](scripts/generate.py#L35) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L36) | Optional; limit selected samples |
| [`--audit-output`](scripts/generate.py#L40) | Optional; local destination |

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
