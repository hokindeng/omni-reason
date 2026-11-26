# Radar echo and initial sky to ground sky

**“Translate weather-radar evolution into a fixed rooftop sky video using an initial sky reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_88` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-88) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.1.0` |
| Final data inventory | 12,222 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/config.py](src/config.py):

> Using the initial ground-level sky Reference as the known first Target frame, translate the synchronized thirty-minute Stanford-area weather-radar time lapse into the subsequent fixed-rooftop sky evolution. In the radar Input, blank or background regions mean no displayed echo above the visualization threshold; colored regions encode radar-reflectivity strength, progressing from blue (weakest) through green, yellow, and orange to red (strongest). Treat these colors as precipitation-echo intensity cues rather than literal sky colors, and do not assume that a blank radar region has no cloud. Preserve the paired source timestamps and return only the sky video.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_88
```

## Task definition

Use radar colors as reflectivity cues rather than literal sky colors, and retain the paired source timestamps. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the initial sky image as the first frame to translate weather-radar sequences into sky-evolution video from a fixed rooftop view.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter reads exact versions of existing Task88 TV2V pairs and binds a fixed selection. It preserves paired media while constructing the initial-sky reference and RV2V sidecars for the same thirty-minute interval.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Stable local and exact-VersionId S3 access to TV2V Task 88 Final. — `parse_s3_uri`, `destination_sample_id`, `load_selection_manifest`, `selected_sample_ids` |
| [core/sample.py](core/sample.py) | Construct Task 88 RV2V sidecars while preserving source media bytes. — `probe_video`, `make_reference`, `validate_source_metadata`, `build_sample` |
| [src/config.py](src/config.py) | Frozen identities for the Task 88 TV2V-to-RV2V conversion. |
| [scripts/generate.py](scripts/generate.py) | Generate canonical Task 88 RV2V Validation locally or create-only in S3. — `file_digest`, `tree_identity`, `s3_inventory`, `upload_or_resume` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_88`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--selection-manifest` (required) | Task-specific source/selection identity file |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--source-prefix` | Prepared input, model or cache location required by this implementation |
| `--local-source` | Prepared input, model or cache location required by this implementation |
| `--local-output` | Destination for samples or a generation record |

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

Reference paths declared by this source: `reference/reference_image1.png`.

Media constants declared by this source: `FRAME_COUNT: 60`, `WIDTH: 64`, `HEIGHT: 64`, `FPS: 6`, `FRAME_COUNT: 60`, `WIDTH: 576`, `HEIGHT: 576`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes prompt explains radar visualization semantics; destination identity preserves ordinal. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
