# Multi person sports phase coordination visualization

**“Visualize volleyball players' action locations, classes and timing on the original clip.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_545` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-545) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | VolleyballDataset |
| Final data inventory | 5,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L21):

> Given this continuous multi-person RGB volleyball clip, return the same clip with the original frame count, FPS, resolution, duration, scene, and time axis unchanged. Add only deterministic overlays: stable anonymous player identities, each player's annotated action, the group activity, a centered phase timeline for the ten-frame context window, per-player action time difference, and a synchronized movement curve. Use P01, P02, ... as stable identities within the clip; identities are deterministic visual track labels and are not claimed as source person IDs. The official VolleyballDataset action and group labels are center-frame annotation snapshots, so the labels are rendered as snapshot labels and are not treated as dense temporal ground truth. Do not add reference media, crop, trim, freeze, redraw, or alter the underlying RGB frames.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Visualize volleyball players' action locations, classes and timing on the original clip. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Jointly visualize the locations, classes and time intervals of multiple people's actions on the original volleyball video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter renders released player/action annotations on RGB windows. The source retains multiple rendering paths, so use the active entry and its contract for frame count and rate.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_read_tracklets`, `_render_frame`, `_encode`, `generate_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_545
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
| [`--raw-root`](scripts/generate.py#L21) | Required; source location or input identity |
| [`--output-dir`](scripts/generate.py#L22) | Optional; local destination |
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

Selected fixed constants from the implementation (different source branches may have different contracts):

| Constant | Value | Definition |
| --- | --- | --- |
| `FPS` | 10.0 | [src/pipeline/config.py](src/pipeline/config.py#L10) |
| `FRAMES` | 64 | [src/pipeline/native64.py](src/pipeline/native64.py#L27) |
| `FPS` | 25 | [src/pipeline/native64.py](src/pipeline/native64.py#L28) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_native64.py](tests/test_native64.py), [tests/test_readable_overlay.py](tests/test_readable_overlay.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
