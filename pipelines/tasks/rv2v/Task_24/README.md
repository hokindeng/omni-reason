# Reference guided bimanual robot exo to head ego translation

**“Translate the same bimanual robot episode from an external front camera to the head-camera view specified by an initial reference image.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_24` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Cross-Camera & Projection Conversion (`V2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-24) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.3.0` |
| Final data inventory | 8,951 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/config.py](src/config.py):

> Using reference_image1 as the initial robot-head-camera view, translate the complete synchronized external-front-camera video into the robot-head-camera view of the same Airbot MMK2 episode. Preserve both arms and dexterous hands, object states, contact events, action order, scene geometry, and frame-level timing.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_24
```

## Task definition

Preserve both arms and hands, object states, contacts, action order and synchronized timing. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reconstruct the same robot manipulation from the external front view into the head-camera view specified by the initial reference image.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A frozen source inventory and selection manifest bind the external/head-camera pair. The generator retrieves pinned source objects, creates the initial-view reference and validates the resulting paired sample.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Frozen Raw inventory and versioned S3 access for Task 24. — `load_jsonl`, `parse_s3_uri`, `canonical_sample_id`, `load_selection_manifest` |
| [core/sample.py](core/sample.py) | Construct Task 24 five-part RV2V samples without rewriting source media. — `probe_video`, `make_reference`, `decoded_first_frame_sha256`, `build_sample` |
| [src/config.py](src/config.py) | Frozen Task 24 identity and semantics. |
| [scripts/generate.py](scripts/generate.py) | Generate Task 24 formal Validation or Full samples locally or in versioned S3. — `utc_now`, `destination_inventory`, `verify_completed_s3_sample`, `verify_existing_s3_objects` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_24`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-prefix` (required) | See the argument declaration for its exact accepted value |
| `--selection-manifest` (required) | Task-specific source/selection identity file |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--local-output` | Destination for samples or a generation record |
| `--receipt-output` | Destination for samples or a generation record |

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

Media constants declared by this source: `FPS: 30`, `WIDTH: 640`, `HEIGHT: 480`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes full manifest is complete sorted and uses canonical final; sealed selection is exact and diverse. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
