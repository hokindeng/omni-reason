# Aerial vehicle trajectory overlay

**“Turn one-time vehicle selections in a reference video into persistent colored boxes and fading trajectories.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_364` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-364) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | UAVDT-Benchmark-M |
| Pipeline version | `1.0.0` |
| Final data inventory | 984 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Use reference/query_markers.mp4 to identify exactly which vehicles to track. Each colored ring appears once, at the first annotated appearance of one target vehicle. In the Target, keep the Input video unchanged and draw a matching-color bounding box around each marked vehicle on every frame where it is observed, together with a fading center-point trail using the current frame and up to the previous 30 consecutively observed frames. Do not annotate unmarked vehicles, do not connect a trail across a missing observation, and do not add IDs, class names, legends, or future positions.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_364
```

## Task definition

Track each selected vehicle consistently and display only the observed history at each frame. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Turn the one-time vehicle selection in the reference video into persistent same-colored boxes and fading historical trajectories on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The UAVDT loader validates the raw inventory and chooses candidate windows. The renderer assigns track colors, draws query markers for the reference and produces causal boxes and trails over the source frames.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic Task_364 candidate selection and sample generation. — `UAVDTTrajectoryPipeline`, `sample_id`, `raw_uri`, `source_record` |
| [src/pipeline/raw_inventory.py](src/pipeline/raw_inventory.py) | Immutable Task_364 Raw inventory validation. — `load_raw_inventory`, `object_by_role`, `archive_uri`, `frame_archive_uri` |
| [src/pipeline/source.py](src/pipeline/source.py) | Direct ZIP readers, deterministic candidates, and fail-closed Raw audit. — `RawPaths`, `SequenceAttributes`, `Candidate`, `Annotation` |
| [src/pipeline/media.py](src/pipeline/media.py) | Deterministic browser-compatible H.264 writer and decoded media audit. — `ffmpeg_executable`, `encode_rgb_frames`, `validate_media` |
| [src/pipeline/renderer.py](src/pipeline/renderer.py) | Deterministic query-marker Reference and causal Target rendering. — `decode_frame`, `track_color`, `first_observation_frames`, `render_query_reference` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_364`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` (required) | Destination for samples or a generation record |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--inventory-only` | Task-specific source/selection identity file |
| `--raw-inventory` | Task-specific source/selection identity file |
| `--raw-inventory-publication` | Task-specific source/selection identity file |
| `--skip-raw-sha` | See the argument declaration for its exact accepted value |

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

Included checks: [tests/test_contracts.py](tests/test_contracts.py), [tests/test_renderer.py](tests/test_renderer.py). Their scope includes formal runtime rejects dependency drift; exact version readback retries a broken range; color is stable and sequence scoped; future rows do not change current frame. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
