# Object permanence repair

**“Restore an object that disappears from the middle of a video using the visible context before and after.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_64` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Temporal Gaps & Object Completion (`R3`) |
| Observed scene domains | Physical and scientific systems (`SCI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-64) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | kubric_movi_a_128x128_1.0.0 |
| Final data inventory | 1,465 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L16):

> Restore the single object that disappears during the middle of the video. Use its visible appearance and motion before and after the gap to keep the same object present throughout the missing interval with a plausible, continuous trajectory. Leave all other objects, the background, camera motion, framing, timing, and video content unchanged.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Restore an object that disappears from the middle of a video using the visible context before and after. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Restore a single object that anomalously disappears mid-video, using its appearance and motion before and after the gap.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The MOVi-A adapter constructs a paired disappearance/completion example from the source RGB and object information, retaining the original video as supervision.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `SourceExample`, `MoviAReader`, `select`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_selected`, `_validate_existing`, `_render`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_64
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
| [`--dataset-root`](scripts/generate.py#L22) | Local TFDS movi_a/128x128/1.0.0 directory |
| [`--output-root`](scripts/generate.py#L28) | Optional; local destination |
| [`--manifest`](scripts/generate.py#L29) | Optional; prepared source/index selection |
| [`--num-samples`](scripts/generate.py#L40) | Generate/resume the first N eligible samples in canonical order |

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
| `WIDTH` | 128 | [src/pipeline/config.py](src/pipeline/config.py#L27) |
| `HEIGHT` | 128 | [src/pipeline/config.py](src/pipeline/config.py#L28) |
| `FPS` | 12.0 | [src/pipeline/config.py](src/pipeline/config.py#L29) |
| `FRAME_COUNT` | 24 | [src/pipeline/config.py](src/pipeline/config.py#L30) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_contract.py](tests/test_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
