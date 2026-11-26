# Industrial procedure keystep timeline overlay

**“Add synchronized procedure-step titles, a segmented timeline and a playback-position indicator to a complete video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_490` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Industry and engineering (`IND`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-490) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 307 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L17):

> Given this complete industrial procedure video, return the same complete video with the original scene, framing, timing, camera motion, and audio unchanged. Add only these deterministic overlays. During every annotated time interval, place the active step name at the top center as large bold white sans-serif text with a compact semi-transparent black square-corner rectangular background sized to the text; remove a leading numeric prefix such as '01_' and replace remaining underscores with spaces. During intervals with no annotated step, show no top text and no top background. At the bottom, add a 56-pixel-high horizontal timeline with 14-pixel left and right margins and a 12-pixel bottom margin. Represent each annotated interval by a solid, square-corner rectangular block whose width is proportional to its exact duration in the full video. Place the blocks inside a semi-transparent black square-corner timeline panel, with a 4-pixel light-gray horizontal track behind them and a small white circular playhead at the current playback position. Use one fixed color per step name, reusing that color if the same step appears again, with this repeating palette in first-appearance order: blue #4E95FE, green #5ECF7D, orange #F7B75A, red #EC6B6B, purple #B97FF7, and teal #66C4CD. The bottom timeline contains no text, numbers, timestamps, legend, or labels; the timeline panel and colored blocks have square corners. Do not crop, trim, freeze, redraw, or otherwise alter the underlying video.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Add synchronized procedure-step titles, a segmented timeline and a playback-position indicator to a complete video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay synchronized step titles, a segmented colored timeline and a playback-position indicator on the complete procedure video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The IndEgo adapter reads the source step intervals, resolves the active step at each timestamp and renders the footer/timeline over the complete original video.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `SourceSample`, `discover_sources`, `read_json`, `load_font`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_490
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
| [`--raw-root`](scripts/generate.py#L37) | Required; source location or input identity |
| [`--output-dir`](scripts/generate.py#L38) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L39) | Optional; limit selected samples |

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
Task checks are available in [eval/test_annotation_parsing.py](eval/test_annotation_parsing.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
