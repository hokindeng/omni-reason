# Robot command state tracking error visualization

**“Visualize commanded and measured robot signals and their errors in synchronized panels.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_341` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Correctness & Quality Assessment (`Q4`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-341) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | DROID droid_raw/1.0.1 successful trajectories; DROID droid_100/1.0.0 RGB with droid_raw/1.0.1 physical timestamps |
| Pipeline version | `1.4.0-full-raw-scale-adapter` |
| Final data inventory | 53,930 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Visualize commanded and measured robot signals and their errors in synchronized panels.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_341
```

## Task definition

Read the visible telemetry reference and align each channel to the corresponding RGB time. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the visible telemetry curves to display synchronized command, measured-value and deviation panels for each channel in robot video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The DROID adapters bind source episodes and physical timestamps. Signal extraction and causal timestamp alignment feed a renderer with fixed error thresholds; the full adapter scales the same rendering contract to immutable raw objects.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/generator.py](src/pipeline/generator.py) | Deterministic DROID-to-RV2V generator for Task 341 sample. — `verify_source`, `percentile_summary`, `index_histogram`, `raw_episode_objects` |
| [src/pipeline/full_raw.py](src/pipeline/full_raw.py) | Scale-only DROID Raw adapter for Task 341 Full generation. — `EpisodeRejected`, `canonical_json`, `iter_candidates`, `download_exact` |
| [core/sample.py](core/sample.py) | Atomic RV2V sample writing and media validation for Task 341. — `probe_video`, `verify_full_decode_and_pts`, `build_metadata`, `write_sample` |
| [src/pipeline/render.py](src/pipeline/render.py) | Render Task 341 Reference/Input/Target media from a pinned DROID episode. — `font`, `decode_text`, `classify_magnitude`, `load_episode` |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_341`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--raw-timestamp-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-dir` | Destination for samples or a generation record |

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

Media constants declared by this source: `FRAME_COUNT: 90`, `FPS: 15`, `WIDTH: 960`, `HEIGHT: 720`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes full raw duplicate role is explicit rejection; full raw causal alignment uses absolute error for color. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
