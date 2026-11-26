# FineVideo RGB to grayscale video conversion

**“Convert an entire RGB video to grayscale while preserving its scene, motion and temporal structure.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_548` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Style, Lighting & Weather Appearance (`E2`) |
| Observed scene domains | Arts and animation content (`ART`); Human activities and interaction (`HUM`); Industry and engineering (`IND`); Nature and Earth observation (`ENV`); Documents, interfaces, and symbolic systems (`DIG`); Video and board games (`GAM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-548) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/runtime.py) |
| Final data inventory | 76,757 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert an entire RGB video to grayscale while preserving its scene, motion and temporal structure. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert the whole video to grayscale while preserving its content, motion and temporal structure.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The FineVideo adapter retrieves version-pinned clips and applies the integer grayscale rule floor((299R + 587G + 114B + 500) / 1000), repeated in all RGB channels. The decoded Target is checked against this exact transformation.

1. Sample assembly and validation: [src/pipeline/runtime.py](src/pipeline/runtime.py). Entry points include `encode_target`, `fetch_source`, `inventory`, `select_eligible`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_548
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
| [`--output`](src/pipeline/runtime.py#L105) | Required; local destination |
| [`--cache`](src/pipeline/runtime.py#L105) | Required; local destination |
| [`--selection`](src/pipeline/runtime.py#L105) | Optional; choices: ['engineering', 'validation', 'all'] |
| [`--num-samples`](src/pipeline/runtime.py#L105) | Optional; limit selected samples |
| [`--eligible-manifest`](src/pipeline/runtime.py#L105) | Optional; prepared source/index selection |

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
Task checks are available in [tests/test_contract.py](tests/test_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
