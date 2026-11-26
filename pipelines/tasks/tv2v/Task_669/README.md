# DarkAct thermal action label panel

**“Identify the action in a thermal clip and show it in a separate right-side panel.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_669` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-669) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 8,769 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Identify the publisher action class shown in this thermal segment. Return the same segment with a separate right-side panel showing the audited publisher action label, while preserving every provided frame.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Identify the action in a thermal clip and show it in a separate right-side panel. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify the human-action class in thermal video and add a label panel on the right while retaining the complete original clip.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The DarkAct adapter binds the released segment/action class and renders a label panel while retaining the full thermal segment.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py). Entry points include `validate`, `source_uri`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_validate_existing`, `generate_sample`, `audit_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_669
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
| [`--raw-root`](scripts/generate.py#L8) | Required; source location or input identity |
| [`--output-root`](scripts/generate.py#L9) | Required; local destination |
| [`--annotation`](scripts/generate.py#L9) | Required |
| [`--expected-commit`](scripts/generate.py#L10) | Required |
| [`--audit-output`](scripts/generate.py#L11) | Optional; local destination |
| [`--no-count-check`](scripts/generate.py#L11) | Optional |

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
Task checks are available in [eval/test_pipeline.py](eval/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
