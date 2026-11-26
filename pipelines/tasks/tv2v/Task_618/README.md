# Calibrated product metric dimension visualization

**“Use a visible calibration marker to overlay a product's 3D box and centimeter dimensions.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_618` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-618) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/generator/generator.py) |
| Final data inventory | 1,024 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/generator/config.py#L43):

> Using the visible 5 cm calibration marker, overlay a temporally stable 3D bounding box and width, depth, and height measurements in centimeters around the product. Preserve the product, camera motion, and timeline. On any frame where the marker is invalid or the product is severely occluded, show UNMEASURABLE instead of dimensions.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Use a visible calibration marker to overlay a product's 3D box and centimeter dimensions. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the video's scale reference to overlay a product's 3D bounding box and centimeter dimensions, switching the status cue when measurement is unavailable.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

An analytical 3D renderer creates calibrated product scenes and paired measurement overlays, with an explicit status when dimensions cannot be measured.

1. Source identity and selection: [src/generator/config.py](src/generator/config.py). Entry points include `CandidateStratum`, `candidate_seed`, `candidate_id`, `candidate_stratum`.
2. Transformation and rendering: [src/generator/render.py](src/generator/render.py). Entry points include `RenderBundle`, `render_frames`, `encode_frames`.
3. Sample assembly and validation: [src/generator/generator.py](src/generator/generator.py). Entry points include `_render_optional`, `validate_sample`, `generate_dataset`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_618
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. This implementation creates procedural scenes with the bundled generator. Prepare its software dependencies and output location; no external source-video collection is required for this route.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--output-root`](scripts/generate.py#L41) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L42) | Optional; limit selected samples |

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
| `WIDTH` | 512 | [src/generator/config.py](src/generator/config.py#L28) |
| `HEIGHT` | 512 | [src/generator/config.py](src/generator/config.py#L29) |
| `FPS` | 12 | [src/generator/config.py](src/generator/config.py#L30) |
| `NUM_FRAMES` | 48 | [src/generator/config.py](src/generator/config.py#L31) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_generator.py](tests/test_generator.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
