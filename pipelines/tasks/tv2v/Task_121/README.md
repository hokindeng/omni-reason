# Indoor video dehazing

**“Remove visible haze from indoor video while preserving the original scene and motion.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_121` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Weather & Visibility Restoration (`R5`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-121) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | REVIDE Indoor |
| Pipeline version | `1.0.0-gate-b` |
| Final data inventory | 48 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Remove the visible haze from this indoor video while preserving the original scene, camera motion, frame timing, framing, colors, textures, and all scene content.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_121
```

## Task definition

Recover the aligned clear appearance without altering the temporal sequence. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove visible haze from indoor video while preserving scene content and shot timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The REVIDE Indoor adapter verifies paired source archives and natural sequences. Generation encodes hazy/clear JPEG pairs into contract-bound videos, with validation of pairing, frames and previously completed samples.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic REVIDE Indoor Task 121 sample pipeline. — `TaskPipeline`, `inventory`, `selected`, `validate_existing` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Download, verify, and discover paired REVIDE Indoor sequences. — `SequenceSource`, `DatasetArchive`, `stable_key`, `sort_key` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [src/pipeline/validation_store.py](src/pipeline/validation_store.py) | Commit-bound Task 121 sample S3 publisher with strict no-overwrite resume. — `ValidationStore`, `generate_validation_samples`, `materialize_existing`, `publish` |
| [src/pipeline/video.py](src/pipeline/video.py) | Decode paired JPEGs and encode contract-bound H.264 videos. — `FramePair`, `EncodingResult`, `validate_existing_video_pair`, `write_and_validate_video_pair` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_121`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dataset-root` | Optional local official REVIDE_inside.zip; otherwise download canonical Raw from S3 |
| `--dataset-uri` | See the argument declaration for its exact accepted value |
| `--output-root` | Local output root or exact-head Task 121 PR 113 sample s3:// prefix |
| `--num-samples` | Generate/resume the first N candidates in the deterministic frozen order |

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

Media constants declared by this source: `FPS: 8`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
