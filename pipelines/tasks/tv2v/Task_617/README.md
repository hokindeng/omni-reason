# Prompt conditioned analog clock time shift

**“Shift an analog clock's displayed time by the instructed number of minutes while retaining its appearance and ticking rhythm.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_617` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Causal, Counterfactual & Rule Reasoning (`Q2`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-617) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/generator/generator.py) |
| Final data inventory | 1,440 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/generator/config.py#L164) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Shift an analog clock's displayed time by the instructed number of minutes while retaining its appearance and ticking rhythm. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Add or subtract the instructed number of minutes from an analog clock's reading while preserving its appearance and ticking rhythm.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The procedural Pillow renderer shares the clock layout and motion between the paired videos. Clock-state and counterfactual checks verify the requested time shift.

1. Source identity and selection: [src/generator/config.py](src/generator/config.py). Entry points include `Candidate`, `validate_candidate_index`, `candidate_mapping`, `candidate_id`.
2. Transformation and rendering: [src/generator/render.py](src/generator/render.py). Entry points include `render_frame_image`, `render_frame_bytes`, `render_video`.
3. Sample assembly and validation: [src/generator/generator.py](src/generator/generator.py). Entry points include `validate_sample`, `_generate_one`, `generate_dataset`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_617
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
| [`--output-root`](scripts/generate.py#L39) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L42) | generate the first N candidates in deterministic order |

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
Task checks are available in [tests/test_config.py](tests/test_config.py), [tests/test_contract.py](tests/test_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
