# Moving cable motion segmentation

**“Highlight moving cable or hose pixels with a translucent colored mask while preserving the scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_471` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Segmentation & Foreground Extraction (`P1`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-471) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 312 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L18):

> Highlight only the moving cable or hose pixels in this video using a translucent {overlay_color_name} mask color (RGB {overlay_color_rgb}) while preserving the original scene, timing, and background.

Braced fields are filled from the selected source record; this is an instruction template.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Highlight moving cable or hose pixels with a translucent colored mask while preserving the scene. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Segment moving cables or hoses at pixel level and overlay semitransparent highlights in the specified color.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

MovingCables labels and flow identify moving cable pixels. The renderer combines the motion mask with a chosen overlay color; the source distinguishes exact uint16 flow decoding from a local smoke-test proxy.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `encode_mp4`, `encode_mp4_with_opencv`, `iter_candidates`, `source_uri_for_package`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_471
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
| [`--dataset-root`](src/pipeline/pipeline.py#L412) | Optional; source location or input identity |
| [`--output-dir`](src/pipeline/pipeline.py#L413) | Optional; local destination |
| [`--source-package`](src/pipeline/pipeline.py#L414) | Optional; source location or input identity |
| [`--source-uri`](src/pipeline/pipeline.py#L415) | Optional; source location or input identity |
| [`--dataset-subdir`](src/pipeline/pipeline.py#L416) | Optional; source location or input identity |
| [`--num-samples`](src/pipeline/pipeline.py#L417) | Optional; limit selected samples |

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
