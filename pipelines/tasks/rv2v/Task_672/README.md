# Av2 multiview rgb and map to synchronized 3d scene bev

**“Convert synchronized seven-camera driving video into a semantic bird's-eye-view trajectory video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_672` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-672) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.1.4` |
| Final data inventory | 1,712 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/pipeline.py](src/pipeline/pipeline.py):

> "Given a synchronized seven-camera driving video and a static map Reference, render the same five seconds as a 50-frame, 10 FPS dynamic bird's-eye-view Target video. The Reference shows only the fixed road map, with no dynamic actors or trails. Its white arrow at the center of the Reference marks the ego position and forward heading at Input/Target frame 26 of 50 (time 2.5 s). It anchors a fixed overhead view for every Target frame, with forward pointing up and left pointing left. Keep the same view and scale throughout, with the map geometry aligned with the Reference while rendering the observed ego and actor footprints, forward headings, and trails accumulated only through the current frame. In Target, draw the current ego footprint and trail cyan (#28DCFF), and its current heading arrow white (#F5F5F5). At frame 26, its position and direction match the Reference arrow; at other times it follows the observed ego pose. Draw actor footprints and trails by the exact category-to-RGB legend below, with white (#F5F5F5) actor heading arrows. In the static map, drivable areas are dark gray (#423A30), pedestrian crossings muted blue (#2D4458), lane boundaries light gray (#B6B2AA), ordinary centerlines brown (#8C7D69), and intersection centerlines sand (#E6B978). Match every Target frame to the same Input time; do not predict future motion. Actor category-to-RGB legend: " + CATEGORY_LEGEND + '.'

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_672
```

## Task definition

Use the static-map reference and one fixed coordinate system to keep actor positions and timing aligned. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the static map to convert seven driving-video streams into synchronously updated semantic bird's-eye trajectories in a fixed coordinate system.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Seven AV2 camera streams form the input mosaic. The geometry module renders the static map and current actor states in the same BEV frame; synchronized windows pair the camera video with the contemporaneous BEV target.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic AV2 seven-camera video and synchronized BEV. — `table_rows`, `synchronized_windows`, `candidate_windows`, `start_encoder` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | Render AV2 static-map Reference and synchronized dynamics in one fixed BEV frame. — `rotation`, `translation`, `city_to_reference`, `to_pixels` |
| [src/pipeline/mosaic.py](src/pipeline/mosaic.py) | Deterministic seven-camera AV2 mosaic at the repository's 720p ceiling. — `render_mosaic` |
| [scripts/generate.py](scripts/generate.py) | Generate Task 672 synchronized RV2V samples from immutable Task 628 Raw. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_672`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--inventory` | Task-specific source/selection identity file |
| `--output` | Destination for samples or a generation record |
| `--raw-uri` | See the argument declaration for its exact accepted value |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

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

Media constants declared by this source: `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes task identity and temporal contract; window selection does not cross gap or overlap. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
