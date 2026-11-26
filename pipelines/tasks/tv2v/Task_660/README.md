# Human motion trail overlay video

**“Show short-term human motion history with current outlines and fading causal silhouettes.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_660` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-660) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Procedural Human Action Videos (PHAV) v2 |
| Final data inventory | 3,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L49):

> Visualize the visible human motion history in this video. Preserve the original RGB frames, frame count, order, timing, viewpoint, and geometry. Draw a two-pixel bright-yellow outline around every currently visible human, then overlay only the preceding fifteen frames of visible human silhouettes as a causal fading trail: recent history is orange-red at higher opacity and older history transitions to cyan-blue at lower opacity. Do not use future frames, predict motion, track identity, or add text, boxes, arrows, or audio.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Show short-term human motion history with current outlines and fading causal silhouettes. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Show visible people's recent motion history with their current silhouettes and causally fading past silhouettes over the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

PHAV masks identify the visible human. The renderer combines the current contour with preceding silhouettes from a fixed history window and audits the decoded overlay.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Candidate`, `PHAVSource`, `inventory`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_source_frame_set_sha256`, `_finalize_render_summary`, `inventory`, `inventory_report`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_660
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
| [`--source-root`](scripts/generate.py#L46) | Optional; source location or input identity |
| [`--source-inventory`](scripts/generate.py#L51) | Optional; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L60) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L62) | Optional; limit selected samples |
| [`--expected-inventory-sha256`](scripts/generate.py#L66) | Optional; prepared source/index selection |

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
| `WIDTH` | 340 | [src/pipeline/config.py](src/pipeline/config.py#L13) |
| `HEIGHT` | 256 | [src/pipeline/config.py](src/pipeline/config.py#L14) |
| `FPS` | 30.0 | [src/pipeline/config.py](src/pipeline/config.py#L15) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
