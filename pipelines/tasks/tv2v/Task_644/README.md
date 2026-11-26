# Rgb to diffuse albedo video

**“Separate surface reflectance from lighting to recover temporally consistent diffuse albedo.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_644` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Physical Property & Response Inference (`Q3`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`); Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-644) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | MPI Sintel |
| Final data inventory | 540 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L15):

> Recover the temporally consistent diffuse albedo video from the rendered RGB video, removing illumination and shading effects while preserving material colors, geometry, motion, framing, and frame order.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Separate surface reflectance from lighting to recover temporally consistent diffuse albedo. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Separate lighting from material appearance to recover temporally consistent diffuse albedo.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

MPI Sintel provides aligned RGB and diffuse-albedo supervision. The pipeline selects matching windows and preserves the source geometry and timing.

1. Source identity and selection: [src/pipeline/sources.py](src/pipeline/sources.py). Entry points include `S3RangeReader`, `Candidate`, `SintelSource`, `_build_candidates`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_source`, `_validate_existing`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_644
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
| [`--dataset-root`](scripts/generate.py#L18) | MPI-Sintel-complete.zip path, extracted root, or immutable Raw S3 URI |
| [`--output-root`](scripts/generate.py#L23) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L25) | Generate/validate first N candidates |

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
| `FPS` | 24.0 | [src/pipeline/config.py](src/pipeline/config.py#L20) |
| `WIDTH` | 1024 | [src/pipeline/config.py](src/pipeline/config.py#L21) |
| `HEIGHT` | 436 | [src/pipeline/config.py](src/pipeline/config.py#L22) |
| `WINDOW_FRAMES` | 24 | [src/pipeline/config.py](src/pipeline/config.py#L23) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
