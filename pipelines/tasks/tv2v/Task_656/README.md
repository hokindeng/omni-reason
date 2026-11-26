# Radial chromatic aberration correction

**“Remove radial chromatic aberration and red/blue edge fringing while retaining scene geometry and motion.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_656` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Imaging Geometry Correction (`R2`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-656) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 847 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L7):

> Remove the radial chromatic aberration and red/blue edge fringing while preserving scene content, geometry, motion, framing, frame order, and timing.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Remove radial chromatic aberration and red/blue edge fringing while retaining scene geometry and motion. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Correct radial chromatic aberration and red/blue edge fringes while preserving the original video content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Inter4K pipeline normalizes source windows, applies a deterministic radial channel displacement to Input and retains the clean counterpart for restoration.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `source_inventory`, `inventory_records`, `inventory_digest`, `_selected_ordinals`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_656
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
| [`--source-dir`](scripts/generate.py#L19) | Optional; source location or input identity |
| [`--output-dir`](scripts/generate.py#L24) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L29) | Optional; limit selected samples |
| [`--inventory-json`](scripts/generate.py#L31) | Optional; prepared source/index selection |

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
| `FPS` | 30 | [src/pipeline/config.py](src/pipeline/config.py#L5) |
| `FRAME_COUNT` | 120 | [src/pipeline/config.py](src/pipeline/config.py#L6) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
