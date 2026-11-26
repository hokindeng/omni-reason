# Synthetic physics RGB to metric depth video

**“Convert RGB video to an aligned depth visualization with a fixed metric scale and color mapping.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_521` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-521) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 14,834 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L14):

> Convert this RGB clip into a temporally aligned depth visualization using the task's fixed metric depth scale and color mapping. Preserve every frame's scene, viewpoint, spatial alignment, and temporal order. Do not predict future frames or normalize the depth range separately for each frame. Use depth in millimeters over the fixed range 0 to 65535 mm. The color legend is depth_mm -> RGB(red, green, blue), with each RGB channel in 0 to 255: 0 -> (68, 1, 84), dark purple; 1000 -> (72, 40, 120), purple; 2000 -> (62, 74, 137), blue-purple; 4000 -> (49, 104, 142), blue; 8000 -> (38, 130, 142), teal; 16000 -> (53, 183, 121), green; 32768 -> (144, 215, 67), yellow-green; 65535 -> (253, 231, 37), yellow. Between adjacent depth anchors, linearly interpolate each RGB channel by depth and round to the nearest integer, with half values rounded up. RGB values define the exact colors; color names are descriptive. Yellow denotes the encoded upper endpoint 65535 mm, not infinite or missing depth. Use this same mapping for all frames and scenes.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert RGB video to an aligned depth visualization with a fixed metric scale and color mapping. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert RGB video into depth visualization with a fixed color map and corresponding scene content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The pipeline builds a bounded candidate census, reads the corresponding source frames and uses one candidate/rendering path for both small and complete generation.

1. Source identity and selection: [src/pipeline/inventory.py](src/pipeline/inventory.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `select_rows`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_521
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TASK521_WORKSPACE__`, `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--source-dir`](scripts/generate.py#L27) | Optional; source location or input identity |
| [`--raw-receipt-dir`](scripts/generate.py#L29) | Optional; source location or input identity |
| [`--inventory`](scripts/generate.py#L30) | Optional; prepared source/index selection |
| [`--output-dir`](scripts/generate.py#L31) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L34) | Optional; limit selected samples |
| [`--release-source-cache`](scripts/generate.py#L39) | Optional; local destination |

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
| `WIDTH` | 288 | [src/pipeline/config.py](src/pipeline/config.py#L6) |
| `HEIGHT` | 288 | [src/pipeline/config.py](src/pipeline/config.py#L6) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
