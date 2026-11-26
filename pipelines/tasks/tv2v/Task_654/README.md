# GPS coordinate conditioned rotating globe marking

**“Mark the displayed latitude/longitude on a rotating globe with an occlusion-aware red ring.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_654` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-654) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | GeoNames cities15000 (2026-09-22 snapshot) + Natural Earth II |
| Final data inventory | 32,850 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L59):

> Read the latitude and longitude shown in the input video. Copy the input exactly and draw a red hollow circle at that coordinate on the rotating Earth whenever it is visible. Hide the marker when the coordinate rotates behind the globe. Do not add or change any text.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Mark the displayed latitude/longitude on a rotating globe with an occlusion-aware red ring. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Read the video's latitude and longitude, then place a red hollow circle at the corresponding location on a rotating globe with occlusion-correct visibility.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

GeoNames coordinates and the Natural Earth texture define a deterministic globe scene. Projection and inverse-projection routines anchor the ring to the surface and hide it when occluded.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Candidate`, `GeoNamesSource`, `source_id`, `inventory`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `GlobeRenderer`, `frame_pair`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_decoded_marker_audit`, `inventory`, `inventory_report`, `select`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_654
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
| [`--output-root`](scripts/generate.py#L53) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L55) | Optional; limit selected samples |
| [`--verify-sources`](scripts/generate.py#L60) | Optional; source location or input identity |
| [`--expect-count`](scripts/generate.py#L62) | Optional |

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
| `WIDTH` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L44) |
| `HEIGHT` | 360 | [src/pipeline/config.py](src/pipeline/config.py#L45) |
| `FPS` | 10 | [src/pipeline/config.py](src/pipeline/config.py#L46) |
| `NUM_FRAMES` | 80 | [src/pipeline/config.py](src/pipeline/config.py#L47) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The bundled, unmodified Roboto Mono font is by The Roboto Mono Project Authors
(copyright 2015) and uses the [SIL Open Font License 1.1](assets/OFL.txt).
Keep this notice with the font when exporting or redistributing the task.

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
