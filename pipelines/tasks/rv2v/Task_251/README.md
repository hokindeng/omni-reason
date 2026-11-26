# Real robot cross view translation

**“Translate an external robot video into its synchronized wrist-camera view, anchored by an initial wrist image.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_251` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Cross-Camera & Projection Conversion (`V2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-251) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.4.0` |
| Final data inventory | 90,517 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/config.py](src/config.py):

> Using reference_image1 as the initial wrist-camera view, translate the synchronized external-camera video into the wrist-camera view of the same robot episode. Preserve the robot action, scene geometry, and frame-level timing.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_251
```

## Task definition

Preserve the same action, scene geometry and frame-level synchronization. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the initial wrist-camera image as an anchor to convert external robot video into a synchronized wrist view of the same manipulation.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source adapter reads existing Task251 paired videos locally or from S3. It binds the source objects, extracts the wrist-view reference and assembles the RV2V sample without inventing a new robot trajectory.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Stable local and S3 access to TV2V Task 251 Final samples. — `parse_s3_uri`, `list_s3_sample_ids`, `list_local_sample_ids`, `load_selection_manifest` |
| [core/sample.py](core/sample.py) | Construct Task 251 RV2V sidecars without rewriting source media. — `probe_video`, `make_reference`, `validate_source_metadata`, `build_sidecars` |
| [src/config.py](src/config.py) | Exact TV2V Task 251 identity plus RV2V adaptation constants. |
| [scripts/generate.py](scripts/generate.py) | Generate Task 251 RV2V locally or by stable S3-to-S3 media copy. — `destination_inventory`, `verify_completed_s3_sample`, `upload_s3_sample`, `process` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_251`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--source-prefix` | Prepared input, model or cache location required by this implementation |
| `--local-source` | Prepared input, model or cache location required by this implementation |
| `--local-output` | Destination for samples or a generation record |
| `--limit` | Bounded selection; source preflight may still inspect more inputs |
| `--selection-manifest` | Task-specific source/selection identity file |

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

Media constants declared by this source: `FPS: 15`, `FRAME_COUNT: 60`, `WIDTH: 320`, `HEIGHT: 180`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes local generation preserves media and masks frame zero; source metadata rejects wrong tv2v commit. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
