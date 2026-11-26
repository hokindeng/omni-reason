# Stereo pair temporal desynchronization correction

**“Correct temporal desynchronization of a stereo pair using the left view as the time reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_474` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Annotation, Behavior & Synchronization Correction (`Q5`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-474) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 10,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/contract.py#L27):

> Use the temporal context in this 28-frame side-by-side stereo RGB video to output the correctly synchronized 20-frame center segment. The left panel is cam_00 and the right panel is cam_01. Treat the left-panel timeline as the timing reference and re-align the right-panel frames so both panels show the same source moment in every output frame. Output the source moments corresponding to input frames 5 through 24 of the left panel, counting from 1. Keep cam_00 on the left and cam_01 on the right, and preserve each camera's distinct viewpoint, RGB appearance, motion continuity, and chronological order. Use only frames present in the input. Do not copy either view into the other, synthesize frames or viewpoints, swap panels, wrap, pad, freeze, or duplicate boundary frames.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Correct temporal desynchronization of a stereo pair using the left view as the time reference. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the left stream as the temporal reference to correct right-stream timing from stereo context and extract the synchronized central segment.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

StereoGenBench windows provide a longer side-by-side context and a synchronized center target. The source roster, raw inventory and contract define the admissible offset and center-window construction.

1. Source identity and selection: [src/pipeline/inventory.py](src/pipeline/inventory.py). Entry points include `Candidate`, `_validate_candidate`, `load_candidates`, `load_raw_inventory`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_474
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

The complete source package includes resources outside Git: `manifests/full_source_roster_v2.json`. Restore them through the [source-resource guide](../../../../docs/source-resources.md).

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--source-root`](scripts/generate.py#L31) | Optional; source location or input identity |
| [`--output-root`](scripts/generate.py#L32) | Optional; local destination |
| [`--selection`](scripts/generate.py#L33) | Optional; prepared source/index selection |
| [`--raw-inventory`](scripts/generate.py#L34) | Required; prepared source/index selection |
| [`--num-samples`](scripts/generate.py#L35) | Optional; limit selected samples |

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
| `SOURCE_FPS` | 15.0 | [src/pipeline/contract.py](src/pipeline/contract.py#L19) |
| `INPUT_FRAMES` | 28 | [src/pipeline/contract.py](src/pipeline/contract.py#L21) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_gate_a.py](tests/test_gate_a.py), [tests/test_gate_b.py](tests/test_gate_b.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
