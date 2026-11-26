# Automatic descriptive caption overlay

**“Select the best matching supplied description and place its exact text as a bottom caption.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_566` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Grounding, Matching & Relations (`P2`) |
| Observed scene domains | Human activities and interaction (`HUM`); Industry and engineering (`IND`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-566) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Panda-70M captions joined to DAMO-NLP-SG/VideoRefer-700K media |
| Final data inventory | 16,625 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Choose the one option that best describes the visible video.
>
> A. &lt;caption option A&gt;
> B. &lt;caption option B&gt;
> C. &lt;caption option C&gt;
> D. &lt;caption option D&gt;
>
> Add only the exact text of that option to the bottom caption band. Preserve the complete source video, including its timing, framing, and scene. Do not add, remove, or alter anything else.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Select the best matching supplied description and place its exact text as a bottom caption. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Choose the provided description that best matches the video and overlay its exact text as a bottom subtitle.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter joins Panda-70M caption records to VideoRefer media, builds the candidate-description task and renders the selected caption on the source video.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `_load_json`, `build_inventory`, `read_exact_source`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `candidates`, `validate_task_sample`, `_generate_one`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_566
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
| [`--inventory`](scripts/generate.py#L21) | Required; prepared source/index selection |
| [`--source-cache`](scripts/generate.py#L22) | Required; local destination |
| [`--output`](scripts/generate.py#L23) | Required; local destination |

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
Task checks are available in [tests/test_task566.py](tests/test_task566.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
