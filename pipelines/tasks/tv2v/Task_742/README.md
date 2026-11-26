# Synthetic rgb to metric depth video

**“Convert RGB video to a stable near-dark/far-bright metric optical-axis depth representation.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_742` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Human activities and interaction (`HUM`); Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`); Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-742) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | stereo-dataset/stereo-dataset |
| Final data inventory | 8,493 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L14):

> Convert the complete RGB input video into the publisher-aligned metric optical-axis depth visualization. Preserve all 81 frame indices, camera view, geometry, temporal order, and 15 fps playback. Use one fixed logarithmic metric scale for every sample: stored uint16 value 0 is invalid/black; for v>0, depth_m=0.1*(50000**((v-1)/65534)); map the stored log-depth code monotonically to fixed grayscale, with nearer valid surfaces darker and farther surfaces lighter. Do not normalize per frame or infer alignment from container timestamps.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert RGB video to a stable near-dark/far-bright metric optical-axis depth representation. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert RGB video into scene- and time-aligned optical-axis depth grayscale with near-dark/far-bright values and stable scale.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter loads paired publisher RGB/depth records, preserves all 81 frame indices and applies the declared optical-axis depth display mapping.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `load_manifest`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `audit`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_742
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--manifest`](scripts/generate.py#L17) | Optional; prepared source/index selection |
| [`--output`](scripts/generate.py#L18) | Optional; local destination |
| [`--cache`](scripts/generate.py#L19) | Optional; local destination |
| [`--scope`](scripts/generate.py#L20) | Optional; choices: ['validation', 'full'] |
| [`--num-samples`](scripts/generate.py#L21) | Optional; limit selected samples |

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
| `WIDTH` | 1280 | [src/pipeline/config.py](src/pipeline/config.py#L10) |
| `HEIGHT` | 1280 | [src/pipeline/config.py](src/pipeline/config.py#L11) |
| `NUM_FRAMES` | 81 | [src/pipeline/config.py](src/pipeline/config.py#L12) |
| `FPS` | 15 | [src/pipeline/config.py](src/pipeline/config.py#L13) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_contract.py](tests/test_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
