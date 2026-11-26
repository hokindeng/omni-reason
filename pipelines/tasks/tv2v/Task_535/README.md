# Laparoscopic surgical smoke removal

**“Remove visible laparoscopic smoke while retaining the tissue, tools and video timing.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_535` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Weather & Visibility Restoration (`R5`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-535) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](scripts/generate.py) |
| Final data inventory | 120 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](scripts/generate.py#L8):

> Remove the visible surgical smoke from this laparoscopic video while preserving the same tissue, instruments, camera motion, framing, colors, textures, frame order, and timing. Do not invent anatomy, instruments, or surgical events.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Remove visible laparoscopic smoke while retaining the tissue, tools and video timing. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove visible smoke from laparoscopic video while preserving the original surgical content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The STSVD adapter matches with_smoke and without_smoke videos by source sequence ID, checks the 100-frame, 1080-by-720, 25-FPS contract and copies the paired encoded media.

1. Source identity and selection: [scripts/inventory.py](scripts/inventory.py).
2. Sample assembly and validation: [scripts/generate.py](scripts/generate.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_535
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
| [`--dataset-root`](scripts/generate.py#L23) | Required; source location or input identity |
| [`--output-root`](scripts/generate.py#L23) | Required; local destination |
| [`--raw-uri`](scripts/generate.py#L23) | Required; source location or input identity |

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
Task checks are available in [tests/test_source.py](tests/test_source.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
