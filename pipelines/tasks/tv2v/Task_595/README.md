# Manim instruction conditioned animation continuation

**“Continue an elementary mathematics animation according to the requested quantities and expression.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_595` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Causal, Counterfactual & Rule Reasoning (`Q2`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-595) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Chimanwakis/manim_animation_dataset |
| Final data inventory | 987 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/source.py#L31):

> Continue the provided Manim-style math animation to match this visual specification:

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue an elementary mathematics animation according to the requested quantities and expression. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the existing elementary-mathematics teaching animation according to the specified quantities and mathematical expression.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter reads Manim source rows, transforms the text/math ordering, renders the scene and extracts displayed text to check the generated sequence.

1. Source identity and selection: [src/source.py](src/source.py). Entry points include `Candidate`, `_replace_with_audit`, `build_prompt_with_audit`, `classify_human_task`.
2. Sample assembly and validation: [src/generator.py](src/generator.py). Entry points include `verify_source`, `_validate_media_contract`, `validate_existing_sample`, `generate_candidate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_595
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
| [`--source-jsonl`](scripts/generate.py#L27) | Required; source location or input identity |
| [`--output-root`](scripts/generate.py#L28) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L31) | Optional; limit selected samples |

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
Task checks are available in [tests/test_container.py](tests/test_container.py), [tests/test_generator.py](tests/test_generator.py), [tests/test_media.py](tests/test_media.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
