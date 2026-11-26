# Global shallow water height anomaly rollout forecasting

**“Predict the next 32 shallow-water height-anomaly frames from the preceding 16 frames.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_534` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Natural & System-State Forecasting (`D3`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-534) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 8,400 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Predict the next 32 shallow-water height-anomaly frames from the preceding 16 frames. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict the next 32 frames of evolution from the first 16 frames of a global shallow-water free-surface-height anomaly field.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The PDEArena adapter reads the recorded shallow-water field, splits a continuous trajectory into history and future windows and applies the same deterministic field renderer.

1. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_read_source`, `_render_frame`, `_encode`, `_validate_existing_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_534
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--source-file`](scripts/generate.py#L17) | Required; source location or input identity |
| [`--split`](scripts/generate.py#L18) | Required; choices: ['train', 'valid', 'test'] |
| [`--seed`](scripts/generate.py#L19) | Required |
| [`--run`](scripts/generate.py#L20) | Required |
| [`--sample-number`](scripts/generate.py#L21) | Required |
| [`--output-root`](scripts/generate.py#L22) | Required; local destination |
| [`--source-uri`](scripts/generate.py#L23) | Required; source location or input identity |
| [`--source-sha256`](scripts/generate.py#L24) | Required; source location or input identity |
| [`--repository-root`](scripts/generate.py#L25) | Required |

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
| `INPUT_FRAMES` | 16 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L22) |
| `TARGET_FRAMES` | 32 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L23) |
| `WIDTH` | 768 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L25) |
| `HEIGHT` | 432 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L26) |
| `FPS` | 4.0 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L27) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_acquire.py](tests/test_acquire.py), [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
