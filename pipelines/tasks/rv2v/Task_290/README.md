# Camera conditioned novel view video rerendering

**“Render a video from a fixed new camera viewpoint specified by its camera reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_290` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Novel-view & Camera-path Synthesis (`V1`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-290) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.3.0` |
| Final data inventory | 30,600 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Rerender the complete input video from the stationary target camera specified by the camera reference. Preserve the same scene, subjects, action, geometry, lighting, frame count, and timing.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_290
```

## Task definition

Retain the same scene and action while respecting the requested camera geometry throughout the clip. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the camera reference to render the entire video from a fixed new viewpoint of the same scene and actions.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source inventory expands paired camera candidates. Camera helpers parse extrinsics and build relative-pose references; generation pairs the corresponding video views and checks their media and reference contracts.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `validate_sample`, `generate` |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | `build_source_inventory`, `load_inventory`, `expand_candidates` |
| [src/pipeline/source.py](src/pipeline/source.py) | `ensure_raw_archive` |
| [src/pipeline/camera.py](src/pipeline/camera.py) | `parse_extrinsic`, `relative_camera_poses`, `build_camera_pose_reference` |
| [src/pipeline/config.py](src/pipeline/config.py) | `candidate_ordinal`, `canonical_sample_id`, `sample_id_for` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_290`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--inventory` | Task-specific source/selection identity file |
| `--inventory-sha256` | Task-specific source/selection identity file |
| `--output-dir` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--selection` | Task-specific source/selection identity file |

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

Reference paths declared by this source: `reference/camera_pose.json`.

Media constants declared by this source: `WIDTH: 1280`, `HEIGHT: 1280`, `FPS: 15`, `FRAME_COUNT: 81`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes canonical sample ids cover the frozen full range; gate b selection is deterministic and complete. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
