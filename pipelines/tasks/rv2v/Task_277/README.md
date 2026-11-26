# Event guided RGB video continuation

**“Continue an RGB camera sequence using synchronized event observations and a preceding RGB reference clip.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_277` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`); Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-277) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | DSEC; M3ED |
| Pipeline version | `0.2.0` |
| Final data inventory | 1,673 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Using the preceding RGB reference clip to preserve appearance, color, and the target-camera viewpoint, generate the next 81 frames from the same RGB camera. Use the temporally synchronized adjacent-camera event visualization to guide motion and brightness changes during the target interval. Preserve continuity from the reference; do not assume that the Event and RGB views are pixel-aligned.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_277
```

## Task definition

Use the preceding RGB reference for color, appearance and viewpoint; use adjacent-camera events for motion without assuming pixel alignment. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use an adjacent camera's event video to guide the continuation of the preceding RGB video in its own camera view.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Separate DSEC and M3ED adapters validate source inventories and calibration. They slice events at exact interval boundaries, render event observations, and assemble the preceding-RGB reference with the following RGB target.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `validate_task_sample`, `generate` |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | `sha256_canonical_lf_text_file`, `canonical_json_digest`, `dsec_record_version_id`, `dsec_record_checksum` |
| [core/sample.py](core/sample.py) | Atomic RV2V sample construction for Task 277. — `probe_video`, `verify_full_decode_and_pts`, `TaskSample`, `build_metadata` |
| [src/pipeline/adapters.py](src/pipeline/adapters.py) | `RenderedWindow`, `DSECSequence`, `DSECAdapter`, `open_sequence` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_277`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--output-dir` | Destination for samples or a generation record |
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
  reference/            Task-specific conditioning assets
```

Reference paths declared by this source: `reference/preceding_rgb.mp4`.

Media constants declared by this source: `REFERENCE_FRAME_COUNT: 20`, `TARGET_FRAME_COUNT: 81`, `FPS: 20`, `WIDTH: 640`, `HEIGHT: 480`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes multisource census is exact and deterministic; source manifest digest and adapter bindings. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
