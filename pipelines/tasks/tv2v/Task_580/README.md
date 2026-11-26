# Robot RGB to publisher depth video

**“Convert robot RGB video to a synchronized grayscale relative-depth appearance video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_580` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-580) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 35,819 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L5):

> Convert this RGB video of a Panda robot into the publisher-style grayscale depth-appearance video of the same scene. Use the publisher's observed polarity: within each frame, nearer visible surfaces are darker and farther visible surfaces are lighter; gray values express depth ordering, not metric distance. Preserve the viewpoint, objects, motion, frame order, timing, continuous gray levels, and native soft/noisy boundaries and invalid/background values. This is a continuous depth map, not a binary foreground mask. Do not threshold, sharpen, recolor, normalize per frame, or add annotations.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert robot RGB video to a synchronized grayscale relative-depth appearance video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert RGB robot video into continuous grayscale relative-depth video of the same scene and motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter checks admitted publisher RGB/depth ZIP members and preserves their unchanged view, scene and temporal pairing.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `load_inventory`, `candidate_key`, `candidates`, `validate_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_580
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
| [`--num-samples`](scripts/generate.py#L15) | Optional; limit selected samples |
| [`--inventory`](scripts/generate.py#L16) | Optional; prepared source/index selection |
| [`--output`](scripts/generate.py#L18) | Optional; local destination |
| [`--selection`](scripts/generate.py#L19) | Optional; prepared source/index selection |
| [`--max-output-bytes`](scripts/generate.py#L23) | Allocation-bound output cap; increase only under the corresponding Full allocation |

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
