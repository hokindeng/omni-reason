# Soccer pitch marking semantic video reconstruction

**“Reconstruct soccer pitch markings and goal frames as a synchronized, class-colored line video on black.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_468` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-468) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](scripts/generate.py) |
| Final data inventory | 9,091 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/rendering.py#L33):

> Reconstruct the pitch markings and goal frames in this soccer video as thin colored lines on a black background. Use cyan for the pitch boundaries, yellow for the halfway line, magenta for the center circle and penalty arcs, green for the penalty-area lines, orange for the goal-area lines, and purple for the goalposts and crossbars. Keep the original camera view and movement, and synchronize the line animation with the input. Continue the markings behind players while keeping the rest of the background black.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Reconstruct soccer pitch markings and goal frames as a synchronized, class-colored line video on black. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reconstruct soccer field markings and goal frames as a class-colored line drawing on black, synchronized with camera motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter binds local source ZIP members to label tables and deterministic windows, decodes the selected RGB/annotation pairs and renders the line representation on the same frame interval.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `SourceError`, `sequence_candidates`, `validate_inventory`, `select_candidates`.
2. Sample assembly and validation: [scripts/generate.py](scripts/generate.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_468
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
| [`--manifest`](scripts/generate.py#L23) | Required; prepared source/index selection |
| [`--num-samples`](scripts/generate.py#L24) | Optional; limit selected samples |
| [`--output-root`](scripts/generate.py#L27) | Optional; local destination |
| [`--raw-readback-receipt`](scripts/generate.py#L29) | Optional; source location or input identity |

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
| `FPS` | 25 | [src/pipeline/rendering.py](src/pipeline/rendering.py#L11) |
| `WINDOW_FRAMES` | 50 | [src/pipeline/rendering.py](src/pipeline/rendering.py#L12) |
| `WIDTH` | 3 | [src/pipeline/rendering.py](src/pipeline/rendering.py#L15) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_input_oracle.py](tests/test_input_oracle.py), [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
