# Analog scanline dropout repair

**“Repair horizontal scanline-dropout damage while retaining the video's scene and motion.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_541` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Built and spatial environments (`BUI`); Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-541) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/generator/generator.py) |
| Final data inventory | 10,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/generator/generator.py#L16):

> Repair the analog tape scanline dropout in this video while preserving the original scene content, motion, colors, framing, and timing.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Repair horizontal scanline-dropout damage while retaining the video's scene and motion. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Repair horizontal band damage caused by analog-tape scan-line dropouts while preserving the original video content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The generator renders procedural scenes, introduces scanline dropout in Input and retains the clean rendered frames as Target. It varies the scene layout as well as the damage.

1. Sample assembly and validation: [src/generator/generator.py](src/generator/generator.py). Entry points include `generate_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_541
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). This implementation creates procedural scenes with the bundled generator. Prepare its software dependencies and output location; no external source-video collection is required for this route.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--output`](scripts/generate.py#L14) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L15) | Optional; limit selected samples |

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

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
