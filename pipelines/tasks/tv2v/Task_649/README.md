# AVA-Kinetics action continuation

**“Continue a named human action for three seconds while retaining the person and scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_649` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Scene & Process Continuation (`D1`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-649) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](scripts/generate.py) |
| Final data inventory | 8 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/renderer.py#L168) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue a named human action for three seconds while retaining the person and scene. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the input video for three seconds with the specified action while preserving the person's identity and scene continuity.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The AVA-Kinetics renderer loads action annotations and the source manifest, builds the action-specific instruction and renders adjacent continuation windows.

1. Transformation and rendering: [src/pipeline/renderer.py](src/pipeline/renderer.py). Entry points include `encode`, `load_kinetics_annotations`, `load_manifest`, `render`.
2. Sample assembly and validation: [scripts/generate.py](scripts/generate.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_649
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--manifest`](src/pipeline/renderer.py#L234) | Required; prepared source/index selection |
| [`--raw-root`](src/pipeline/renderer.py#L235) | Required; source location or input identity |
| [`--kinetics-annotations`](src/pipeline/renderer.py#L236) | Required |
| [`--output`](src/pipeline/renderer.py#L237) | Required; local destination |
| [`--pipeline-commit`](src/pipeline/renderer.py#L238) | Required |
| [`--num-samples`](src/pipeline/renderer.py#L239) | Optional; limit selected samples |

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
| `FPS` | 16 | [src/pipeline/renderer.py](src/pipeline/renderer.py#L17) |
| `WIDTH` | 640 | [src/pipeline/renderer.py](src/pipeline/renderer.py#L18) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_renderer.py](tests/test_renderer.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
