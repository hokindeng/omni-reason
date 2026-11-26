# Multi camera reference guided video super resolution

**“Restore an ultra-wide low-resolution video using a synchronized wide-camera reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_301` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`); Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-301) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | RealMCVSR |
| Pipeline version | `0.2.0` |
| Final data inventory | 206 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/config.py](src/config.py):

> Restore the synchronized low-resolution ultra-wide video to its original high-resolution ultra-wide appearance, using the synchronized wide-angle reference video while preserving timing, content, motion, and field of view.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_301
```

## Task definition

Recover detail while preserving the ultra-wide input's viewpoint, content and timing. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the synchronized wide-angle reference to faithfully super-resolve low-resolution ultrawide-angle video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The RealMCVSR source loader discovers synchronized frame sequences. An inventory fixes candidate identities, selected archive members are materialized, and native PNG windows are encoded into the input, reference and target media.

| Implementation | What to inspect |
| --- | --- |
| [src/archive_inventory.py](src/archive_inventory.py) | Create the stable full-dataset candidate identity from a 7z listing. — `InventoryEntry`, `list_split_archive`, `listed_paths`, `build_inventory` |
| [src/source.py](src/source.py) | Fail-closed RealMCVSR synchronized source discovery. — `Candidate`, `discover_candidates`, `source_sample_id` |
| [core/sample.py](core/sample.py) | Build canonical five-part Task 301 RV2V samples. — `verify_existing_sample`, `build_sample` |
| [src/media.py](src/media.py) | Deterministic PNG-sequence to MP4 conversion and probing. — `validate_frame_window`, `encode_frames`, `probe_video` |
| [src/config.py](src/config.py) | Task 301 immutable identities and media policy. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_301`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dataset-root` (required) | Prepared input, model or cache location required by this implementation |
| `--inventory` (required) | Task-specific source/selection identity file |
| `--output-root` (required) | Destination for samples or a generation record |
| `--source-uri` (required) | Prepared input, model or cache location required by this implementation |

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

Reference paths declared by this source: `reference/reference_video.mp4`.

Media constants declared by this source: `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_archive_inventory.py](tests/test_archive_inventory.py), [tests/test_gate_b.py](tests/test_gate_b.py), [tests/test_media.py](tests/test_media.py). Their scope includes stable global ordinals and windows; rejects cross role drift; loads exact eight and builds members; rejects noncanonical selection. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
