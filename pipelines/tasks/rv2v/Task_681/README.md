# AgiBot goal image conditioned short horizon rollout

**“Continue a robot's grasping or transport action toward the referenced goal state.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_681` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Goal- & Instruction-conditioned Action Generation (`D2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-681) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 891,595 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/source.py](src/source.py):

> Continue the robot manipulation so that the scene reaches the target state shown in the reference image.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_681
```

## Task definition

Preserve the real head-camera viewpoint and continue from the visible action history. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the robot grasping or transporting objects toward the target state specified in the reference image.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The AGIBOT adapter builds a versioned source census and deterministic ten-second windows. Exact-frame cuts form the input and continuation, while a goal image is extracted as the reference and outputs are written atomically.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | Exact-frame real-head-camera RV2V generation for Task 681. — `run`, `probe`, `decode_all`, `cut_video` |
| [src/source.py](src/source.py) | Versioned existing-S3 Beta census and deterministic 10-second windows. — `canonical`, `window_starts`, `source_lock`, `census_rows` |
| [scripts/generate.py](scripts/generate.py) | List or create the frozen sample Task 681 Validation samples. — `exact_clean_head`, `frozen_selection` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_681`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--mode` (required) | Execution mode defined by the original entry |
| `--census` (required) | Task-specific source/selection identity file |
| `--output-root` | Destination for samples or a generation record |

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

Media constants declared by this source: `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/__init__.py](tests/__init__.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes reference requires separate endpoint frame; input target timing and nonoverlap. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
