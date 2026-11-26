# Lane topology annotation

**“Draw lane centerlines and directed lane connectivity consistently across a driving video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_256` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-256) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 1,712 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Identify the lane structure of the road in the driving video. In every frame, draw each lane centerline in a consistent color, and mark lane connectivity with short arrows from the end of each lane to the start of its successor lane. Keep the same color for the same lane across frames and keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_256
```

## Task definition

Use the annotated reference views to maintain lane identities; preserve the underlying driving scene. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the reference annotations to visualize lane centerlines and predecessor/successor relations in every driving-video frame, maintaining lane identities across frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The catalog pairs OpenLane-V2 subset_A annotations with AV2 frames and poses. Geometry transforms and interpolated poses project a scene-level lane map; the renderer applies a stable lane palette and successor arrows. Start, middle and end annotated frames form the references.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/catalog.py](src/pipeline/catalog.py) | Deterministic scene catalog for OpenLane-V2 subset_A and AV2 assets. — `canonical_sha256`, `annotation_paths`, `timestamp_from_annotation_path`, `locate_av2_log_root` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | Rigid transforms, pose interpolation, clipping, and camera projection. — `Pose`, `matrix_to_quaternion`, `quaternion_to_matrix`, `slerp` |
| [src/pipeline/render.py](src/pipeline/render.py) | Static scene-map construction and lossless lane-topology video rendering. — `LaneInstance`, `SceneMap`, `PoseTable`, `RenderStats` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen task-wide contract for Task 256. — `PipelineConfig`, `validate`, `manifest_dict`, `digest` |
| [src/pipeline/sample_io.py](src/pipeline/sample_io.py) | Atomic five-part RV2V sample writer and Raw/Reference relationship audit. — `reference_frame_indices`, `VideoProbe`, `probe_video`, `write_reference_frames` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_256`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--inventory` (required) | Task-specific source/selection identity file |
| `--annotation-root` (required) | Prepared input, model or cache location required by this implementation |
| `--av2-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--report` (required) | Destination for samples or a generation record |
| `--skip-raw-audit` | See the argument declaration for its exact accepted value |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
  reference/            Task-specific conditioning assets
```

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
