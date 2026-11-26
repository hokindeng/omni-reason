# Accident driver attention prediction

**“Overlay driving-attention heatmaps that evolve with the traffic situation.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_504` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Attention & Gaze Estimation (`P4`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-504) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 1,278 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Watch the driving video and predict where a driver's attention would go. Overlay a semi-transparent attention heatmap on every frame using the fixed colormap, shifting the heat toward emerging hazards as they appear, approach, and unfold, matching the true recorded driver fixations. Keep everything else in the video unchanged.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Overlay driving-attention heatmaps that evolve with the traffic situation. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict driving attention and overlay a heatmap that changes with traffic risk on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter binds source-video and attention identities, composites the heatmap deterministically and audits decoded codec error. External journals support crash recovery without changing the sample identity.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `source_identity`, `load_selection`, `SourceReader`, `read`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `encode`, `validate_timestamps`, `audit`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `inventory`, `validate_full_population`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_504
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
| [`--source-manifest`](scripts/generate.py#L19) | Optional; prepared source/index selection |
| [`--manifest-sha256`](scripts/generate.py#L20) | Optional; prepared source/index selection |
| [`--manifest-version-id`](scripts/generate.py#L21) | Optional; prepared source/index selection |
| [`--source-root`](scripts/generate.py#L22) | Optional verified local mirror; otherwise use exact S3 versions |
| [`--output`](scripts/generate.py#L24) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L25) | Optional; limit selected samples |
| [`--stage`](scripts/generate.py#L26) | Optional; choices: ['validation', 'full'] |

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
