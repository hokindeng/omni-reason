# Crowd flow direction

**“Visualize crowd distribution and movement on the original video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_20` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-20) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | VSCrowd |
| Pipeline version | `1.0.0` |
| Final data inventory | 497 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Visualize the crowd flow by overlaying density, tracked head positions, short motion trails, and direction arrows on the video.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_20
```

## Task definition

Keep head locations, displacement directions and density overlays aligned to the observed crowd. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay a dynamic visualization of crowd distribution and flow on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VSCrowd adapter loads JPEG frame sequences and head-track annotations. Rendering adds head dots, speed-colored displacement arrows and a density heatmap before canonical sample encoding.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic VSCrowd JPEG frames and tracks to canonical TV2V samples. — `SourceFormatError`, `Candidate`, `AnnotationData`, `CandidateFacts` |
| [src/pipeline/legacy_renderer.py](src/pipeline/legacy_renderer.py) | Task 20 — Crowd Flow Direction Prediction Pipeline (Method B) — `parse_annotation`, `speed_to_color`, `process_video` |
| [src/pipeline/config.py](src/pipeline/config.py) | Stable Task 20 task-level constants. |
| [scripts/generate.py](scripts/generate.py) | Standard local-only command-line entry point for the Task 20 VSCrowd pipeline. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_20`. Its original location settings are `__OMNI_DATA_ROOT__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Directory containing videos/<sequence>/*.jpg and annotations/<sequence>.txt; no data is downloaded. |
| `--output-root` (required) | Destination for samples or a generation record |
| `--num-samples` | Generate only the first N deterministic candidates. Existing valid candidates count toward N and are skipped. |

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

Media constants declared by this source: `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
