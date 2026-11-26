# Anakin local appearance swap

**“Replace the specified local surface color or text in a video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_641` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Human activities and interaction (`HUM`); Object-centric and product scenes (`OBJ`); Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-641) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | AlexBlck/ANAKIN |
| Final data inventory | 233 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Replace the specified local surface color or text in a video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Replace the specified surface's color or text in the video according to the instruction.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The ANAKIN adapter loads paired appearance edits, preflights the media and instruction, and generates admitted original/edited pairs.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `load_source_plan`, `load_rights_manifest`, `select_candidates`, `select_requested_candidates`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_641
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. To reproduce the frozen source plan, set it to `tv2v-data`: the plan hash in [src/pipeline/config.py](src/pipeline/config.py) covers the plan with that bucket name filled in, so any other value stops generation with "source plan hash does not match". Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--raw-root`](scripts/generate.py#L18) | Optional; source location or input identity |
| [`--source-plan`](scripts/generate.py#L19) | Optional; source location or input identity |
| [`--rights-manifest`](scripts/generate.py#L20) | Optional; prepared source/index selection |
| [`--output`](scripts/generate.py#L21) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L23) | Optional; limit selected samples |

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
Task checks are available in [tests/test_task641_pipeline.py](tests/test_task641_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
