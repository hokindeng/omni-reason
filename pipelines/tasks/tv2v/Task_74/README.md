# Timelapse prediction

**“Continue a fixed-camera cloud time-lapse into the immediately following interval.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_74` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Natural & System-State Forecasting (`D3`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-74) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/canonical_renderer.py) |
| Final data inventory | 785 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/canonical_renderer.py#L22):

> Continue this fixed-camera time-lapse into the immediately following interval, preserving the scene, viewpoint, framing, time-lapse speed, cloud-motion trend, and illumination evolution. Do not introduce cuts, camera motion, or new objects.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue a fixed-camera cloud time-lapse into the immediately following interval. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue fixed-camera cloud timelapse into the immediately following interval.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The canonical accepted-raw renderer separates consecutive time-lapse windows and writes the four-file video-to-video samples; the retained legacy renderer is a separate implementation.

1. Sample assembly and validation: [src/pipeline/canonical_renderer.py](src/pipeline/canonical_renderer.py). Entry points include `load_manifest`, `resolve_source`, `encode`, `render`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_74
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
| [`--manifest`](src/pipeline/canonical_renderer.py#L247) | Required; prepared source/index selection |
| [`--output`](src/pipeline/canonical_renderer.py#L248) | Required; local destination |
| [`--pipeline-commit`](src/pipeline/canonical_renderer.py#L249) | Required |
| [`--num-samples`](src/pipeline/canonical_renderer.py#L250) | Optional; limit selected samples |
| [`--raw-root`](src/pipeline/canonical_renderer.py#L257) | Optional; source location or input identity |
| [`--cache-dir`](src/pipeline/canonical_renderer.py#L258) | Optional; local destination |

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
| `FPS` | 10 | [src/pipeline/canonical_renderer.py](src/pipeline/canonical_renderer.py#L19) |
| `WIDTH` | 640 | [src/pipeline/canonical_renderer.py](src/pipeline/canonical_renderer.py#L20) |
| `FPS` | 10 | [src/pipeline/legacy_renderer.py](src/pipeline/legacy_renderer.py#L43) |
| `WIDTH` | 640 | [src/pipeline/legacy_renderer.py](src/pipeline/legacy_renderer.py#L44) |
| `WINDOW_FRAMES` | 128 | [src/pipeline/legacy_renderer.py](src/pipeline/legacy_renderer.py#L45) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_canonical_renderer.py](tests/test_canonical_renderer.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
