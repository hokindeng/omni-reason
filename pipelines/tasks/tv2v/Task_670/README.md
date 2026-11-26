# Textured animation to skeletal motion visualization

**“Convert a textured animation into a temporally aligned joint-and-bone motion visualization.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_670` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Joints & Skeletal Structure (`G2`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-670) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | UniML3D Objaverse and Objaverse-XL-Rigged-Animated-Renders |
| Final data inventory | 8,285 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [generate.py](generate.py) |

## Example

Instruction defined in [the source](src/config.py#L13):

> Convert the textured animated object into a skeletal motion visualization. Show its joints and connecting bones inside a white three-dimensional coordinate grid from a fixed elevated oblique viewpoint, looking diagonally downward from one side. Keep this skeleton-view camera fixed throughout the clip; it is independent of the RGB input camera, so the skeleton's projected orientation need not match the input image. Preserve the same articulated action, motion phase, frame rate, and complete selected timeline segment. Remove the textured surface and appearance; do not add an appearance reference.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert a textured animation into a temporally aligned joint-and-bone motion visualization. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert video of an animated object's surface into a 3D joint-skeleton visualization with the original action timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter verifies complete publisher RGB/skeleton pairs, splits admitted synchronized windows and preserves the source animation timing.

1. Source identity and selection: [src/config.py](src/config.py).
2. Sample assembly and validation: [src/pipeline.py](src/pipeline.py). Entry points include `inspect_pair`, `validate_sample`, `generate_one`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_670
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python generate.py --help
```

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

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_segmentation.py](tests/test_segmentation.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
