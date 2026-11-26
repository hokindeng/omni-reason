# Robot skeleton action visualization

**“Overlay a robot skeleton from a synchronized reference video onto the input video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_283` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Annotation Rendering & Spatiotemporal Alignment (`X3`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-283) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.0.0` |
| Final data inventory | 3,874 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Overlay the synchronized colored robot skeleton from the Reference video onto the corresponding frames of the Input video. Preserve the Input scene, motion, timing, and all pixels outside the Reference video's colored link lines and joint markers.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_283
```

## Task definition

Maintain the reference skeleton's joint identities, projected locations and temporal alignment with the observed robot. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay the reference video's colored robot skeleton on the input with corresponding spatial alignment and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The DROID loader discovers candidates from a frozen roster. Franka forward kinematics and calibrated camera projection produce skeleton geometry; the sample pipeline renders and validates the paired RGB/reference/overlay media.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Formal DROID-to-five-part RV2V pipeline for Task 283. — `TaskPipeline`, `s3`, `run`, `inspect_source` |
| [src/pipeline/source.py](src/pipeline/source.py) | Frozen Task 283 source roster and DROID candidate discovery. — `ObjectSpec`, `SourceSpec`, `Candidate`, `extrinsic_iou` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | Official-DROID Franka kinematics and calibrated skeleton projection. — `KinematicFrame`, `ProjectionResult`, `franka_skeleton_frames`, `pose_xyz_euler_matrix` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task-level constants for the Task 283 RV2V migration. |
| [src/pipeline/contracts.py](src/pipeline/contracts.py) | Task 283 five-part media validation and additive publication. — `file_sha256`, `video_metadata`, `validate_sample`, `publish_sample` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_283`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--cache-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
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

Reference paths declared by this source: `reference/robot_skeleton.mp4`.

Media constants declared by this source: `FPS: 15`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes reference is white outside skeleton and composites exact marks; partly offscreen physical links are not background rays. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
