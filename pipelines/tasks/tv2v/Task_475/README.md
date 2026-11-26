# Front RGB to automotive radar return power

**“Recover the synchronized forward-view automotive radar return-power video from nine RGB driving frames.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_475` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-475) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Boreas Autonomous Driving Dataset |
| Final data inventory | 10,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L56):

> Given the nine front-facing RGB frames paired to consecutive Boreas Navtech radar scan midpoints, reconstruct the synchronized nine-frame automotive radar return-power video for only the forward region inside the front camera's calibrated horizontal field of view. Render the official radar power/FFT-intensity measurements in the frozen top-down camera-forward Cartesian grid, with the vehicle at bottom center, forward up, and right to the right; pixels outside the calibrated front-view wedge must be black. Preserve frame order and scene motion. Do not output calibrated physical reflectivity, depth, occupancy, LiDAR, future frames, annotations, timestamps, or legends.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Recover the synchronized forward-view automotive radar return-power video from nine RGB driving frames. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert nine front-view RGB driving frames into synchronized overhead radar-echo-intensity video in the same order, constrained to the forward field of view.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Boreas adapter pairs camera observations to consecutive radar scan midpoints and renders measured radar power on a calibrated camera-forward Cartesian grid, clipping to the front camera's horizontal field of view.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Candidate`, `_semantic_inventory_digest`, `load_inventory`, `inventory_by_key`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `load_matrix`, `render_radar`, `render_camera`, `encode_video`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_media_source_records`, `_validate_media_probe`, `validate_existing_sample`, `generate_one`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_475
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

The complete source package includes resources outside Git: `source_manifests/2026-09-11_boreas_9f_inventory.json.gz`. Restore them through the [source-resource guide](../../../../docs/source-resources.md).

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--output-root`](src/pipeline/pipeline.py#L610) | Optional; local destination |
| [`--raw-cache`](src/pipeline/pipeline.py#L615) | Optional; local destination |
| [`--num-samples`](src/pipeline/pipeline.py#L621) | Optional; limit selected samples |
| [`--gate-b-selection`](src/pipeline/pipeline.py#L623) | Optional; prepared source/index selection |
| [`--audit-output`](src/pipeline/pipeline.py#L625) | Optional; local destination |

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
| `FPS` | 4 | [src/pipeline/config.py](src/pipeline/config.py#L37) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
