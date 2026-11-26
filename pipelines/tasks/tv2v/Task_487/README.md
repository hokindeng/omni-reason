# Workout form error annotation

**“Mark when a specified workout-form error occurs and display the action and state in a synchronized footer.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_487` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Correctness & Quality Assessment (`Q4`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-487) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 3,875 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/pipeline.py#L15):

> Preserve the exercise footage, frame order, and timing. In the reserved black footer, name the exercise and show the current status of each assessed form-error category: elbow and knee errors for overhead press, or knees-forward and knees-inward errors for squat. Show ERROR in red only while the corresponding form error occurs; otherwise show No annotated error. Do not correct the movement, draw body masks or skeletons, or assess other error types.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Mark when a specified workout-form error occurs and display the action and state in a synchronized footer. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify intervals of the specified exercise error and synchronously label the action name and classification state in a black bottom bar.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Fitness-AQA temporal error annotations drive a black footer. Every decoded source frame is retained while the active annotation changes with time.

1. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `candidates`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_487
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
| [`--repository`](src/pipeline/pipeline.py#L139) | Required |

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
