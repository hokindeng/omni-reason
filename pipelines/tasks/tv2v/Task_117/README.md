# Fisheye video rectification

**“Rectify fisheye video into a perspective view.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_117` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Imaging Geometry Correction (`R2`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-117) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | TUM VI official EuRoC 1024_16 |
| Pipeline version | `1.0.1-gate-b` |
| Final data inventory | 5,558 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Rectify fisheye video into a perspective view.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_117
```

## Task definition

Preserve scene content and temporal correspondence while applying the camera's calibrated distortion correction. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Undistort fisheye video into a perspective video while preserving scene content and temporal correspondence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The TUM VI adapter discovers official sequences and calibration from folders or TAR archives. Rectification maps transform paired frames onto the output canvas; candidate and media checks enforce the source contract.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Workflow 2.0.0 sample implementation for Task 117. — `Candidate`, `PipelineConfig`, `build_candidates`, `load_privacy_log` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Discover and read TUM VI sequences from extracted folders or official TAR files. — `Calibration`, `SequenceSource`, `canonical_raw_archive_key`, `canonical_raw_s3_uri` |
| [src/pipeline/config.py](src/pipeline/config.py) | Configuration constants for Task 117. |
| [src/pipeline/rectify.py](src/pipeline/rectify.py) | Frame conversion, fisheye rectification, and H.264 video writing. — `to_uint8_gray`, `build_rectification_maps`, `fit_to_canvas`, `rectified_pairs` |
| [scripts/generate.py](scripts/generate.py) | Generate Task 117 samples after the complete privacy checkpoint is recorded. — `positive_int`, `candidate_indices` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_117`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dataset-root` (required) | Prepared input, model or cache location required by this implementation |
| `--privacy-log` (required) | See the argument declaration for its exact accepted value |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

The original entry also requires its source privacy/admission log; it is an input to the frozen candidate policy, not a replacement for camera calibration.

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

Media constants declared by this source: `FPS: 20`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
