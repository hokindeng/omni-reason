# Piano performance to score

**“Transcribe a piano performance into a synchronized scrolling symbolic piano roll.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_89` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Language, Vision & Symbol Transcription (`X2`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-89) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | PianoVAM v1.1 |
| Final data inventory | 2,412 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L32):

> Generate the aligned scrolling symbolic piano-roll that represents the notes played in this piano performance window.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Transcribe a piano performance into a synchronized scrolling symbolic piano roll. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Transcribe piano-performance video into a symbolic piano roll that scrolls in synchronization with the performance.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The PianoVAM adapter pairs the performance video with symbolic note information and renders both views on the same source interval.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `render_performance`, `render_score`, `validate_task_sample`, `_validate_validation_uri`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_89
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
| [`--output-root`](scripts/generate.py#L26) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L28) | Process only the first N deterministic candidates |
| [`--selection-file`](scripts/generate.py#L30) | Generate only the explicit sample candidate selection JSON |
| [`--source-inventory`](scripts/generate.py#L32) | Version-pinned Task 89 Raw inventory JSON |
| [`--source-inventory-sha256`](scripts/generate.py#L34) | SHA-256 of --source-inventory |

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
| `FPS` | 10 | [src/pipeline/config.py](src/pipeline/config.py#L19) |
| `WIDTH` | 960 | [src/pipeline/config.py](src/pipeline/config.py#L20) |
| `HEIGHT` | 540 | [src/pipeline/config.py](src/pipeline/config.py#L21) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
