# Indoor 3d object box visualization

**“Project oriented 3D boxes for indoor object instances onto each video frame.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_145` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | 3D Shape & Pose (`G4`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-145) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `1.3.0-20s-segments-explicit-color-mapping` |
| Final data inventory | 9,988 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Project oriented 3D boxes for indoor object instances onto each video frame.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_145
```

## Task definition

Keep object-to-color identities fixed and maintain spatial consistency as the camera moves. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Project fixed-color oriented 3D bounding boxes for the specified indoor instances onto each frame, preserving spatial consistency under camera motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

ARKitScenes poses and cuboids define the geometry. Near-plane clipping and camera projection produce visible box segments; prompt/mapping helpers bind each object to a color and rendering follows the complete capture.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task_145 deterministic complete-capture generation pipeline. — `frame_timestamp`, `nearest_pose`, `Task145Pipeline`, `candidates` |
| [src/pipeline/source.py](src/pipeline/source.py) | Frozen manifest loading, selective S3 retrieval, and safe archive extraction. — `Candidate`, `download_s3`, `download_manifest`, `load_candidates` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | ARKitScenes pose, cuboid, clipping, and projection geometry. — `cuboid_corners`, `parse_pose`, `clip_near`, `camera_corners` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic Task_145 frame rendering and H.264 encoding. — `instance_color_rgb`, `encode` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_145 configuration. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_145`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-ids` | Generate named frozen candidates while retaining their canonical sample indices. |
| `--manifest` | Task-specific source/selection identity file |
| `--output` | Destination for samples or a generation record |
| `--download-raw` | Selectively download the manifest and requested archives from canonical Raw S3. |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Media constants declared by this source: `FPS: 5`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
