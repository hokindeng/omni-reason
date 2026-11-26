# Mobile ui next action prediction

**“Predict the next phone tap from the screen history and user goal, then mark it with an expanding ring.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_486` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Future Trajectories & Interaction Anticipation (`D4`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-486) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 1,450,058 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L29):

> The goal on this phone is: {instruction} Watch the sequence of screens so far and predict the user's next tap. Extend the video on the current screen and render an expanding ring centered at the exact true tap position. Keep everything else on the screen unchanged.

Braced fields are filled from the selected source record; this is an instruction template.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Predict the next phone tap from the screen history and user goal, then mark it with an expanding ring. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict the next tap from phone-interaction history and the user goal, then continue the final screen with an expanding ring marking the tap location.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

AITW records supply complete screen prefixes and true tap coordinates. The adapter excludes non-tap actions, preserves the history and appends a ring on the current screen at the recorded target location.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `load_history`, `load_retained_episode`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `generate`, `raw_sources_for`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_486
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
| [`--repository`](scripts/generate.py#L14) | Required; use the exported task directory (for example, `--repository .`) |
| [`--manifest`](scripts/generate.py#L15) | Required; prepared source/index selection |
| [`--source-root`](scripts/generate.py#L16) | Required; source location or input identity |
| [`--raw-publication`](scripts/generate.py#L17) | Required; source location or input identity |
| [`--output`](scripts/generate.py#L18) | Required; local destination |
| [`--scope`](scripts/generate.py#L19) | Optional; choices: ['validation', 'full'] |
| [`--num-samples`](scripts/generate.py#L21) | Optional; limit selected samples |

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
Task checks are available in [eval/test_expanded_intake.py](eval/test_expanded_intake.py), [eval/test_maximum_policy.py](eval/test_maximum_policy.py), [eval/test_pipeline.py](eval/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
