# Street scene city option selection

**“Identify the filming city from street-view video and highlight the matching city-country option.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_552` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Grounding, Matching & Relations (`P2`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-552) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | BitRobot/FrodoBots-Mini-4K |
| Final data inventory | 6,695 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Use the moving street scene and the four English city-and-country option cards at the bottom to identify where the scene was recorded. Return the complete input video unchanged, adding only a bright green rounded rectangular outline around the correct option card in every frame. Preserve the street scene, all four cards, all text, framing, timing, and every other visual detail. Do not remove, replace, blur, crop, recolor, or add anything else.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Identify the filming city from street-view video and highlight the matching city-country option. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify the filming city from the street scene and box the corresponding city-country option in every original video frame.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The FrodoBots adapter combines the scene with its fixed candidate-option panel and renders the correct selection using a single deterministic source-to-sample path.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `render_videos`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_load_json`, `load_catalog`, `validate_gate_b_selection`, `_read_timestamp_rows`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_552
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
| [`--catalog`](scripts/generate.py#L21) | Required |
| [`--inventory`](scripts/generate.py#L22) | Required; prepared source/index selection |
| [`--output-dir`](scripts/generate.py#L23) | Optional; local destination |
| [`--cache-dir`](scripts/generate.py#L24) | Optional; local destination |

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
| `WIDTH` | 960 | [src/pipeline/config.py](src/pipeline/config.py#L17) |
| `HEIGHT` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L18) |
| `FPS` | 10.0 | [src/pipeline/config.py](src/pipeline/config.py#L21) |
| `NUM_FRAMES` | 80 | [src/pipeline/config.py](src/pipeline/config.py#L22) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_full_pipeline.py](tests/test_full_pipeline.py), [tests/test_render.py](tests/test_render.py), [tests/test_selection.py](tests/test_selection.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
