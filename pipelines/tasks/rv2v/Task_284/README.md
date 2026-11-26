# Robot EEF action visualization

**“Overlay the robot end-effector coordinate frame from a synchronized reference onto the input video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_284` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Annotation Rendering & Spatiotemporal Alignment (`X3`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-284) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.0.2` |
| Final data inventory | 8,953 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Overlay the synchronized end-effector coordinate-frame visualization from the Reference video onto the corresponding frames of the Input video. Preserve the Input scene, motion, timing, and all pixels outside the Reference video's red, green, and blue coordinate axes and dark origin mark.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_284
```

## Task definition

Keep axis orientation, projected end-effector position and timing consistent with the same robot episode. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Synchronously overlay the reference video's end-effector coordinate frame on the input video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The pipeline reads measured DROID end-effector poses and camera calibration, projects coordinate axes and overlays them on RGB frames. It also supports identity-checked carry-forward of previously audited samples.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Formal Raw-to-four-file pipeline for Task 284. — `TaskPipeline`, `s3`, `run`, `prepared_items` |
| [src/pipeline/source.py](src/pipeline/source.py) | Frozen Task 284 source roster and DROID EEF candidate discovery. — `ObjectSpec`, `SourceSpec`, `Candidate`, `file_sha256` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | Measured DROID end-effector pose projection and paper-style rendering. — `ProjectionResult`, `pose_xyz_euler_matrix`, `eef_axis_points_base`, `project_base_points` |
| [src/pipeline/carry_forward.py](src/pipeline/carry_forward.py) | Strict local manifest for audited, byte-identical Task 284 carry-forward. — `digest_json`, `load_manifest`, `TaskSampleId`, `sample_map` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task-level constants for Task 284. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_284`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--cache-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--carry-forward-manifest` | Task-specific source/selection identity file |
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

Reference paths declared by this source: `reference/eef_pose.mp4`.

Media constants declared by this source: `FPS: 15`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes axis points follow pose rotation; projection identity camera. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
