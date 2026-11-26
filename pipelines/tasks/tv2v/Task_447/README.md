# Instruction guided vfx editing

**“Add the instructed moving visual effect to the specified subject or location in a video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_447` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Built and spatial environments (`BUI`); Human activities and interaction (`HUM`); Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-447) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 605 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Add the instructed moving visual effect to the specified subject or location in a video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Add dynamic visual effects to the specified subject or location in the original video according to the text instruction.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The implementation pairs native RefVideo6M targets with source inputs, checks native media, and retimes Input without changing decoded frame content before writing the pair.

1. Source identity and selection: [src/pipeline/inventory.py](src/pipeline/inventory.py). Entry points include `load_inventory`, `select_indices`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_447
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
| [`--output-root`](scripts/generate.py#L24) | Optional; local destination |
| [`--inventory`](scripts/generate.py#L25) | Optional; prepared source/index selection |
| [`--num-samples`](scripts/generate.py#L31) | Optional; limit selected samples |
| [`--native-cache`](scripts/generate.py#L35) | local-only CRC-bound source inspection cache |
| [`--stage`](scripts/generate.py#L38) | Optional; choices: ['local', 'validation', 'full'] |
| [`--audit-output`](scripts/generate.py#L42) | Optional; local destination |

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
