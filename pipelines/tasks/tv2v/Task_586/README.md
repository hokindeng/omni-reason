# How2Sign ASL sentence prefix reconstruction

**“Prepend the missing beginning of a signing video according to the complete English sentence.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_586` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Language, Vision & Symbol Transcription (`X2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-586) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 27,614 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L6):

> The Input video shows only the latter part of this sentence in sign language. Use the English sentence above to reconstruct the missing earlier signing and output the complete signed sentence. Preserve the same signer, frontal viewpoint, green-screen background, framing, speed, and motion order, and keep the observed Input suffix unchanged.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Prepend the missing beginning of a signing video according to the complete English sentence. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the complete English sentence to prepend the missing opening of sign-language video while preserving the provided later segment.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source index and staged input inventory define the paired signing sequence. The encoder builds the prefix-completion pair while retaining the provided later segment.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py). Entry points include `validate`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `prompt_for_candidate`, `load_candidates`, `select_candidates`, `load_source_inventory`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_586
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
| [`--candidate-inventory`](scripts/generate.py#L28) | Required; prepared source/index selection |
| [`--source-inventory`](scripts/generate.py#L29) | Required; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L30) | Required; local destination |
| [`--audit-output`](scripts/generate.py#L31) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L32) | Optional; limit selected samples |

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
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
