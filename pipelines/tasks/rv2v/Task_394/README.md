# Synchronized stereo rgb to disparity visualization

**“Generate a left-view-aligned disparity visualization from synchronized rectified stereo videos.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_394` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-394) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | DSEC |
| Pipeline version | `0.1.0` |
| Final data inventory | 862 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Using the synchronized rectified right-camera reference video, convert the left-camera input video into a frame-aligned disparity visualization. Preserve the exact frame count, timing, resolution, and driving sequence. Use the fixed task-wide 0-192 source-pixel Turbo color scale and render invalid disparity pixels as black.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_394
```

## Task definition

Keep the disparity color scale fixed and preserve frame alignment between the left input and right reference. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use synchronized rectified stereo driving video to generate a left-view-aligned disparity video with a fixed color scale.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The DSEC census selects source windows and verifies an adapter contract. Generation stages stereo observations and publisher disparity, colorizes disparity with the fixed mapping and writes paired media plus metadata.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/generator.py](src/pipeline/generator.py) | `generate_candidate`, `target_frames` |
| [src/pipeline/raw.py](src/pipeline/raw.py) | `stage_sequence` |
| [src/pipeline/media.py](src/pipeline/media.py) | `file_identity`, `load_rgb`, `colorize_disparity`, `encode_video` |
| [src/pipeline/census.py](src/pipeline/census.py) | `CensusError`, `canonical_bytes`, `digest`, `sealed` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_394`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--selection` (required) | Task-specific source/selection identity file |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--source-uri-prefix` (required) | Prepared input, model or cache location required by this implementation |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--adapter-contract` (required) | See the argument declaration for its exact accepted value |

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

Reference paths declared by this source: `reference/right_camera.mp4`.

Media constants declared by this source: `FRAME_COUNT: 30`, `FPS: 10`, `WIDTH: 640`, `HEIGHT: 480`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_audit_validation.py](tests/test_audit_validation.py), [tests/test_census.py](tests/test_census.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes validate audit rejects scale drift; create only is idempotent and rejects drift; family and split are source family scoped; candidate order is deterministic and nonoverlapping. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
