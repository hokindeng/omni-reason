# CAD primitive type visualization

**“Recolor the CAD primitives in a construction animation according to their geometric type.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_619` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Segmentation & Foreground Extraction (`P1`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-619) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | SketchGraphs filtered construction sequences |
| Final data inventory | 9,804,899 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L16):

> Color each CAD primitive by type throughout the construction animation: points magenta, lines blue, circles orange, and arcs green. Preserve the drawing order, geometry, timing, and white background.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Recolor the CAD primitives in a construction animation according to their geometric type. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Recolor CAD construction animation by primitive type with temporal consistency.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SketchGraphs adapter reads filtered construction sequences and renders points, lines, circles and arcs using a stable type-to-color mapping.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `render_frame`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Candidate`, `candidate_for_index`, `validate`, `_validate_receipt`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_619
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--source-root`](scripts/generate.py#L38) | Required; source location or input identity |
| [`--source-receipt`](scripts/generate.py#L39) | Optional; source location or input identity |
| [`--output-root`](scripts/generate.py#L40) | Required; local destination |
| [`--stage`](scripts/generate.py#L41) | Optional; choices: ['smoke', 'validation', 'full'] |
| [`--num-samples`](scripts/generate.py#L44) | Optional; limit selected samples |
| [`--audit-output`](scripts/generate.py#L47) | Optional; local destination |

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
| `WIDTH` | 512 | [src/pipeline/config.py](src/pipeline/config.py#L22) |
| `HEIGHT` | 512 | [src/pipeline/config.py](src/pipeline/config.py#L23) |
| `FPS` | 8 | [src/pipeline/config.py](src/pipeline/config.py#L24) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
