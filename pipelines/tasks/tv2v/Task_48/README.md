# Rehabilitation action assessment

**“Correct the specified movement phase, posture or contact relationship in a rehabilitation video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_48` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Annotation, Behavior & Synchronization Correction (`Q5`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-48) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/production.py) |
| Final data inventory | 483 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/production.py#L166) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Correct the specified movement phase, posture or contact relationship in a rehabilitation video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Correct the pose, ground contact or movement amplitude in a specified phase of human motion according to the instruction.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The entry combines the declared rehabilitation segmentation, video and pose roots with the ExeCheck source. These are separate required inputs to the task's census and deterministic generation path.

1. Sample assembly and validation: [src/pipeline/production.py](src/pipeline/production.py). Entry points include `Candidate`, `_load_execheck_pose`, `_read_execheck_bounds`, `execheck_candidates`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_48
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
| [`--rehab-segmentation`](scripts/generate.py#L22) | Required |
| [`--rehab-video-root`](scripts/generate.py#L23) | Required |
| [`--rehab-pose-root`](scripts/generate.py#L24) | Required |
| [`--execheck-root`](scripts/generate.py#L25) | Required |
| [`--output-root`](scripts/generate.py#L26) | Optional; local destination |
| [`--census-output`](scripts/generate.py#L27) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L28) | Optional; limit selected samples |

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

Selected fixed constants from the implementation (different source branches may have different contracts):

| Constant | Value | Definition |
| --- | --- | --- |
| `FPS` | 30 | [src/pipeline/production.py](src/pipeline/production.py#L26) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
