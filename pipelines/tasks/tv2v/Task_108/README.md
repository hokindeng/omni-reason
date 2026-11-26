# Pedestrian future position edit

**“Show a specified pedestrian's actual future appearance registered back into the current scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_108` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-108) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | MOT17 / MOTChallenge pedestrian tracking benchmark |
| Pipeline version | `0.25.3` |
| Final data inventory | 392 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Show a specified pedestrian's actual future appearance registered back into the current scene.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_108
```

## Task definition

Preserve the base scene and use the same person's future observations; the target is a noncausal future-position edit. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Register the specified pedestrian's actual future images to the current scene to create a noncausal future-position ghosting video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Source track annotations and candidate configurations identify the pedestrian and temporal windows. Camera-compensated transforms are constrained by a local walking corridor; rendering and decoded-region checks preserve pixels outside the intended edit.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Validated Raw-to-four-file pipeline for Task 108. — `validate_task_sample`, `validate_decoded_edit_region`, `validate_decoded_input_frame`, `validate_decoded_target_frame` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/corridor.py](src/pipeline/corridor.py) | Fail-closed local walking-corridor constraint for camera-compensated edits. — `assess_subject_trajectory`, `constrain_transforms_to_local_corridor`, `preserve_base`, `fit_local_line_family` |
| [src/pipeline/generate.py](src/pipeline/generate.py) | Deterministic loading, validation, and rendering helpers for Task 108. — `BBox`, `TrackAnnotation`, `load_config`, `candidate_config_paths` |
| [src/pipeline/population.py](src/pipeline/population.py) | Deterministic full-population audit for Task 108. — `audit_population`, `verify_exclusion_cases`, `build_population_configs` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_108`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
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
```

Media constants declared by this source: `INPUT_FRAME_COUNT: 51`, `TARGET_FRAME_COUNT: 31`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
