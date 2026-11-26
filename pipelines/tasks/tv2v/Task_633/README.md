# Desktop gui action event visualization

**“Overlay mouse-click and drag-destination markers at the recorded time and screen position.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_633` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-633) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](scripts/generate.py) |
| Final data inventory | 5,402 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Overlay each visible mouse click and drag destination at its time and screen position. Use a cyan square for a single click, nested cyan squares for a double click, and a magenta square for a drag destination. Keep the original video timing and scene unchanged elsewhere; do not show typed content.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Overlay mouse-click and drag-destination markers at the recorded time and screen position. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay mouse-click and drag-endpoint markers on screen recordings according to event type, time and screen position.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The screen-recording adapter binds source events to their timestamps and coordinates and renders the task's event-type marker shapes.

1. Sample assembly and validation: [scripts/generate.py](scripts/generate.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_633
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--archive`](scripts/generate.py#L15) | Required |
| [`--app`](scripts/generate.py#L16) | Required |
| [`--task-id`](scripts/generate.py#L17) | Required |
| [`--output-root`](scripts/generate.py#L18) | Required; local destination |
| [`--commit`](scripts/generate.py#L19) | Required |
| [`--source-uri`](scripts/generate.py#L20) | Required; source location or input identity |
| [`--source-version-id`](scripts/generate.py#L21) | Required; source location or input identity |
| [`--source-sha256`](scripts/generate.py#L22) | Required; source location or input identity |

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
Task checks are available in [tests/test_task633.py](tests/test_task633.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
