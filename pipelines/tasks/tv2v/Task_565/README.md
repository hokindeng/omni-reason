# Reverse stroke order redrawing

**“Reverse a sketch's whole-stroke drawing order while keeping each stroke's shape and direction.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_565` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Inverse Processes & Order Reconstruction (`Q1`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-565) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 1,000,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L33):

> Redraw the same sketch from a blank canvas by replaying its complete strokes in reverse order. Preserve the shape and drawing direction of each stroke, reveal the strokes progressively, and end with the same completed sketch.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Reverse a sketch's whole-stroke drawing order while keeping each stroke's shape and direction. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reverse the drawing order of all strokes in the line drawing while preserving each stroke's shape and drawing direction.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Quick, Draw! stroke sequences are rendered twice: the original order and the reverse stroke order. Validation compares the paired drawing sequences.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `load_census`, `validate_drawing`, `source_uri`, `iter_candidates`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `render_pair`, `validate_pair`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `generate_one`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_565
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
| [`--num-samples`](scripts/generate.py#L44) | Optional; limit selected samples |
| [`--selection`](scripts/generate.py#L45) | Optional; prepared source/index selection |
| [`--output`](scripts/generate.py#L47) | Optional; local destination |
| [`--raw-root`](scripts/generate.py#L48) | Optional; source location or input identity |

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
| `FPS` | 12 | [src/pipeline/config.py](src/pipeline/config.py#L27) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [eval/test_pipeline.py](eval/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
