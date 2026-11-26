# Tracking error correction

**“Correct a drifting yellow tracking box using the initially correct track.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_194` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Annotation, Behavior & Synchronization Correction (`Q5`) |
| Observed scene domains | Human activities and interaction (`HUM`); Transportation and mobility (`TRN`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-194) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Final data inventory | 13,819 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> The yellow box overlaid on this video is an object-tracking result that contains errors: it may drift away from the target, jump to a wrong object, lag behind, change to a wrong size, or disappear while the target is still visible. The box is correct at the beginning of the video. Output the same video with the yellow box corrected so that it tightly follows the intended target in every frame, and keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_194
```

## Task definition

Keep the original target identity and fit the box to that object throughout the video. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the correct opening box to repair a single target's yellow tracking box so that it stays aligned with the original target.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The TrackingNet adapter reads frozen candidates and source boxes. A portable seeded corruption process constructs tracking-error episodes; rendering pairs corrupted and corrected boxes, followed by media and identity validation.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | End-to-end deterministic Task 194 sample generation. — `canonical_metadata_bytes`, `build_metadata`, `validate_sample_directory`, `publish_sample_to_s3` |
| [src/pipeline/source.py](src/pipeline/source.py) | TrackingNet Raw and frozen candidate-inventory access. — `canonical_json_bytes`, `inventory_digest`, `parse_s3_uri`, `s3_client` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic frame resizing, box rasterization, and MP4 encoding. — `output_geometry`, `line_width`, `resize_rgb`, `scale_box` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen task-wide configuration for Task 194. — `PipelineConfig`, `validate`, `manifest_dict` |
| [src/pipeline/corruption.py](src/pipeline/corruption.py) | Portable seeded tracking-error episode construction. — `Box`, `Episode`, `CorruptionPlan`, `HashStream` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_194`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-inventory` (required) | Task-specific source/selection identity file |
| `--output-root` (required) | Destination for samples or a generation record |
| `--audit-output` (required) | Destination for samples or a generation record |
| `--expected-commit` (required) | Actual producing checkout identity |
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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
