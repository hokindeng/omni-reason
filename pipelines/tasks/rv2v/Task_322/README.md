# Reference conditioned physical point tracking

**“Track the exact material point marked in a first-frame reference image.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_322` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Transportation and mobility (`TRN`); Robotics and embodied agents (`ROB`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-322) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.1.0` |
| Final data inventory | 2,145 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> The Reference image shows the desired first frame of the Target video and is temporally aligned with frame 0 of the Input video. The center of the red marker identifies one specific material point on an object or scene surface. Track the projected location of that exact same surface point throughout the Input video. Do not keep the marker at a fixed screen coordinate, move it to the object center, or substitute a nearby point. Show no marker while the point is occluded or outside the frame, and resume tracking it when it becomes visible again. Do not draw a trajectory, and preserve the original video everywhere else.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_322
```

## Task definition

Hide the marker during occlusion or when outside the frame; resume on the same point when visible, without drawing a trajectory. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Track the same surface point indicated by the red point in the first-frame reference and overlay its marker according to visibility.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The TAP-Vid loaders read DAVIS and RGB-stacking archives and normalize point/occlusion annotations. Selection verifies the fixed census; rendering draws the query reference and visibility-aware target markers.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `validate_sample`, `write_sample`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | `verify_archive`, `require_nonempty_test_archive` |
| [src/pipeline/media.py](src/pipeline/media.py) | `probe_mp4`, `write_mp4` |
| [src/pipeline/render.py](src/pipeline/render.py) | `draw_point_marker`, `render_query_frame`, `render_target_frames` |
| [src/pipeline/config.py](src/pipeline/config.py) | `DatasetSpec`, `canonical_sample_id`, `marker_radius`, `archive_uri` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_322`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-dir` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--selection-manifest` | Task-specific source/selection identity file |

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

Reference paths declared by this source: `reference/query_frame.png`.

Media constants declared by this source: `FPS: 25`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes validation evidence digest and create only write; candidate order and first visible rebase. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
