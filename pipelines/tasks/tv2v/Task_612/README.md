# MRI to radiotherapy CT synthesis

**“Translate aligned axial MR slices into the corresponding radiotherapy CT appearance sequence.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_612` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-612) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | SynthRAD2023 Task 1 |
| Final data inventory | 2,594 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L14):

> Convert this sequence of 16 consecutive, spatially aligned axial MR slices into the corresponding radiotherapy CT appearance. Preserve the patient anatomy, spatial alignment, slice order, and anatomical continuity across frames. Produce one CT slice for each MR input slice; do not duplicate frames or create a static video.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Translate aligned axial MR slices into the corresponding radiotherapy CT appearance sequence. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert consecutive axial MR slices into radiotherapy-CT appearance while preserving anatomy and correspondence between slices.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

SynthRAD2023 paired MR/CT volumes provide spatially aligned windows. The renderer applies the task's fixed plane and window display transforms.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py). Entry points include `Candidate`, `source_sample_id`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_render_plane`, `_render_window`, `encode_video`, `_load_case`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_612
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
| [`--manifest`](scripts/generate.py#L18) | Required; prepared source/index selection |
| [`--raw-root`](scripts/generate.py#L19) | Required; source location or input identity |
| [`--output-root`](scripts/generate.py#L20) | Required; local destination |
| [`--pipeline-commit`](scripts/generate.py#L21) | Required |
| [`--num-samples`](scripts/generate.py#L22) | Optional; limit selected samples |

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
| `WIDTH` | 512 | [src/pipeline/config.py](src/pipeline/config.py#L27) |
| `HEIGHT` | 512 | [src/pipeline/config.py](src/pipeline/config.py#L28) |
| `FPS` | 4 | [src/pipeline/config.py](src/pipeline/config.py#L29) |
| `NUM_FRAMES` | 16 | [src/pipeline/config.py](src/pipeline/config.py#L30) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
