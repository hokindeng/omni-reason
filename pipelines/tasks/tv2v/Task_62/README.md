# Video depth enhancement

**“Generate the synchronized right-eye view of a video while preserving the scene and action.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_62` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Cross-Camera & Projection Conversion (`V2`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-62) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 1,715 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L14):

> Generate the synchronized right-eye stereo view of this video as if the camera moved 10 centimeters to the right, parallel to the image plane. Preserve the scene, subjects, motion, timing, lighting, and render style.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Generate the synchronized right-eye view of a video while preserving the scene and action. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert a single video stream into a synchronized right-eye stereo view that preserves content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source includes paired stereo rendering paths for Sintel and Dynamic Replica. Each path binds left/right media and preserves the sequence's camera and timing contract.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Candidate`, `candidates`, `IndexedCandidate`, `discover_candidates`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_62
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
| [`--dataset`](src/pipeline/pipeline.py#L531) | Required; choices: ['sintel', 'dynamic-replica'] |
| [`--source-root`](src/pipeline/pipeline.py#L536) | Optional; source location or input identity |
| [`--output-root`](src/pipeline/pipeline.py#L541) | Optional; local destination |
| [`--num-samples`](src/pipeline/pipeline.py#L546) | Optional; limit selected samples |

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
| `FPS` | 24 | [src/pipeline/config.py](src/pipeline/config.py#L8) |
| `WIDTH` | 1024 | [src/pipeline/config.py](src/pipeline/config.py#L9) |
| `HEIGHT` | 436 | [src/pipeline/config.py](src/pipeline/config.py#L10) |
| `FPS` | 30 | [src/pipeline/dynamic_replica.py](src/pipeline/dynamic_replica.py#L17) |
| `WIDTH` | 1280 | [src/pipeline/dynamic_replica.py](src/pipeline/dynamic_replica.py#L18) |
| `HEIGHT` | 720 | [src/pipeline/dynamic_replica.py](src/pipeline/dynamic_replica.py#L19) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_fast.py](tests/test_fast.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
