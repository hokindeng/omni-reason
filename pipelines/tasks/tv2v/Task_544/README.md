# Uncropped full frame video stabilization

**“Stabilize camera shake without cropping away the original field of view and complete exposed borders.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_544` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Imaging Geometry Correction (`R2`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-544) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | DeepStab; BIT_StabFR; MotionStab_ICCV2023 |
| Final data inventory | 1,303 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L129):

> Stabilize the input video without cropping: remove unintended high-frequency camera shake while preserving intentional camera motion, the complete original field of view, scene content, subject motion, timing, and visual appearance. Fill exposed boundaries from temporally visible content when possible and use temporal completion only for regions never observed; keep the output canvas, resolution, frame count, frame rate, duration, and playback speed unchanged.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Stabilize camera shake without cropping away the original field of view and complete exposed borders. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Stabilize camera shake while preserving the original field of view and temporally completing borders exposed by stabilization.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The three-source pipeline checks native stabilized pairs, measures motion and constructs the overscan/boundary-completion samples under a fixed-window contract.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_pairing`, `validate_task_sample`, `audit_sample`, `_selected_candidates`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_544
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
| [`--source-cache-root`](scripts/generate.py#L47) | Local cache for the pinned DeepStab, BIT/StabFR, and MotionStab Raw objects |
| [`--output-root`](scripts/generate.py#L52) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L56) | Process the first N canonical candidates, including valid skipped samples |
| [`--stage`](scripts/generate.py#L69) | local is safe; validation is sample evidence; final requires merged sample code |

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
| `WINDOW_FRAMES` | 81 | [src/pipeline/config.py](src/pipeline/config.py#L102) |
| `FPS` | 30 | [src/pipeline/config.py](src/pipeline/config.py#L104) |
| `WIDTH` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L105) |
| `HEIGHT` | 360 | [src/pipeline/config.py](src/pipeline/config.py#L106) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
