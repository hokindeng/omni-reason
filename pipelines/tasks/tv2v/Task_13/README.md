# Novel view generation

**“Generate a smooth full-turn view of an object while keeping its appearance consistent across viewpoints.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_13` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Novel-view & Camera-path Synthesis (`V1`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-13) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.1.0` |
| Final data inventory | 8,916 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Generate a smooth 360-degree turntable video of the same object. Preserve its identity, geometry, color, texture, camera elevation, and camera distance across every viewpoint.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_13
```

## Task definition

Preserve object identity, geometry and the specified turntable camera behavior. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Generate a smooth 360-degree turntable video of the input object while maintaining consistency across viewpoints.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

ABO spin sequences and GSO assets use separate candidate plans. The GSO branch runs a pinned Blender renderer with a fixed camera contract and selective background-contrast policy; the paired views are assembled under one task interface.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task 13 approved sparse-view to full-orbit pipeline. — `Candidate`, `domain_hash`, `assignment`, `validate_task_sample` |
| [src/pipeline/blender_render.py](src/pipeline/blender_render.py) | Pinned Blender 4.3.2 GSO renderer: blender -b -P blender_render.py -- job.json. — `fail`, `world_bounds`, `set_camera` |
| [src/pipeline/abo.py](src/pipeline/abo.py) | `eligible_spins`, `plans`, `local_frame_paths` |
| [src/pipeline/background_contrast.py](src/pipeline/background_contrast.py) | Deterministic selective GSO background-contrast policy. — `sample_id`, `repair_sample_ids`, `repair_id_list_sha256`, `validate_policy_contract` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate_n_views`, `validate_gso_camera_contract` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_13`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` | Destination for samples or a generation record |
| `--raw-cache` | Prepared input, model or cache location required by this implementation |
| `--num-samples` | Process exactly the first N deterministic candidates |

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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_background_contrast.py](tests/test_background_contrast.py), [tests/test_metadata_and_publication.py](tests/test_metadata_and_publication.py). Their scope includes frozen repair set identity; composite preserves opaque foreground rgb; metadata 1 2 binds full commit; fingerprint excludes pipeline provenance. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
