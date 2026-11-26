# Eye in hand RGB to bilateral tactile video translation

**“Translate an eye-in-hand RGB grasp sequence into the same interval of left/right tactile-marker video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_627` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-627) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Arthur12137/SoftVTBench |
| Final data inventory | 4,213 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt_v1.txt):

> Given the synchronized eye-in-hand RGB video, generate one bilateral GelSight Mini marker RGB video for the same episode and exact frame interval. Place the publisher's left-finger marker view in the left half and right-finger marker view in the right half. Preserve native tactile appearance, contact onset and release, deformation, motion, frame count, frame order, and 20 FPS timing. Do not predict future frames, swap fingers, add labels, resize either tactile panel, interpolate, repeat frames, or mix episodes.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Translate an eye-in-hand RGB grasp sequence into the same interval of left/right tactile-marker video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert eye-in-hand RGB grasping video into left/right finger tactile-marker video over the same interval.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SoftVTBench adapter verifies the source-media inventory and renders the synchronized visual/tactile pair according to the fixed prompt.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Candidate`, `load_episodes`, `build_candidates`, `candidate_record`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `verify_source_media`, `load_raw_manifest`, `verify_candidate_raw`, `render_media`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_627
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
| [`--source-root`](src/pipeline/pipeline.py#L187) | Optional; source location or input identity |
| [`--output-root`](src/pipeline/pipeline.py#L188) | Optional; local destination |
| [`--raw-manifest`](src/pipeline/pipeline.py#L189) | Optional; prepared source/index selection |
| [`--raw-s3-uri`](src/pipeline/pipeline.py#L190) | Optional; source location or input identity |
| [`--num-samples`](src/pipeline/pipeline.py#L191) | Optional; limit selected samples |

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
| `FPS` | 20.0 | [src/pipeline/config.py](src/pipeline/config.py#L12) |
| `FRAME_COUNT` | 81 | [src/pipeline/config.py](src/pipeline/config.py#L13) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
