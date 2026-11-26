# Synthetic RGB to long term point track visualization

**“Track sixteen referenced points across multiple subjects and draw short, visibility-aware colored trails.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_492` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-492) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | PointOdyssey v1.2 |
| Pipeline version | `3.3.1` |
| Final data inventory | 8 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> The reference image shows the first frame of the input video with sixteen colored query points on multiple different moving subjects. Track exactly those points through this short video. Keep the original scene, camera view, and timing. At each visible point, draw a dot in its reference color and a line showing its path over the latest 12 frames (0.4 seconds), including the current frame. Do not add numbers or text. Hide a point and its trail while it is occluded or outside the image. If it reappears, use the same color and start a new trail; do not connect across the hidden interval. Do not introduce other tracked points.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_492
```

## Task definition

Preserve point identities and subject diversity, and do not substitute camera motion for physical subject motion. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Track the 16 specified points across multiple subjects in the first-frame reference and overlay same-colored short trajectories according to visibility.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

PointOdyssey annotations provide source tracks. A fixed-camera motion filter rejects invalid projections, manual subject regions support diverse query selection, and the renderer uses the original 2D coordinates for reference markers and target trails.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Single Validation/Full-capable entry point with deterministic first-N semantics. — `runtime`, `metadata_for`, `inspect_existing`, `rename_directory_new` |
| [src/pipeline/source.py](src/pipeline/source.py) | Version-bound Raw acquisition and complete physical-archive rehearsal. — `load_query_scope`, `member_kind`, `VerifiedParts`, `Source` |
| [src/pipeline/render.py](src/pipeline/render.py) | Bounded, deterministic paired video rendering from original publisher frames. — `draw_tracks`, `encoder`, `probe_video`, `render_pair` |
| [src/pipeline/camera_motion.py](src/pipeline/camera_motion.py) | Offline publisher 3D motion filter; manual regions supply subject scope. — `fixed_camera_motion` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task constants. A behavioral change requires a new sample evidence cycle. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_492`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/install_runtime.py](scripts/install_runtime.py); from the exported task directory, inspect its options with:

```bash
python scripts/install_runtime.py --help
```

This implementation uses its task-specific configuration and source manifests; inspect the linked entry before supplying data.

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

Reference paths declared by this source: `reference/query_points.png`.

Media constants declared by this source: `FRAME_COUNT: 81`, `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_behavior.py](tests/test_behavior.py), [tests/test_object_diversity.py](tests/test_object_diversity.py), [tests/test_query_variants.py](tests/test_query_variants.py). Their scope includes single subject never becomes part variants; two objects balanced one sample; preview enumerates each base window only once; variant ids are distinct and grouping stays source local. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
