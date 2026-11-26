# Event guided synchronized depth video reconstruction

**“Reconstruct a synchronized depth visualization from RGB and event observations.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_415` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-415) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | EventKitchen |
| Pipeline version | `2.0.0` |
| Final data inventory | 32 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/contract.py](src/pipeline/contract.py):

> Reconstruct the synchronized measured depth sequence from the RGB video, using the paired event stream only as the declared reference and preserving exact timestamps. Render valid depth in millimetres with the frozen linear OpenCV 4.11.0 TURBO scale: 200 mm = LUT 0 / #30123B, 525 mm = LUT 64 / #28BCEB, 850 mm = LUT 128 / #A4FC3C, 1175 mm = LUT 191 / #FB8122, and 1500 mm = LUT 255 / #7A0403; intermediate valid depths use the same linear LUT mapping. Render 0, 65535, and all values outside 200–1500 mm as black (#000000), without adaptive normalization or depth completion.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_415
```

## Task definition

Represent scene distance and motion on the depth clock while preserving cross-modal temporal correspondence. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the synchronized event reference to convert RGB video into depth visualization with corresponding scene distances and motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The EventKitchen adapter validates official splits and defect intervals. A bounded event slicer, RGB/depth timestamps and source census select valid windows; media helpers render and encode the aligned conditioning, reference and depth target.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/generation.py](src/pipeline/generation.py) | Formal EventKitchen RV2V census and canonical 81-frame sample builder. — `SequenceSource`, `sequence_source_from_extracted_root`, `verify_sequence_source`, `build_sequence_census` |
| [src/pipeline/source_inventory.py](src/pipeline/source_inventory.py) | Official EventKitchen v2 archive identities and sequence member contract. — `ArchiveIdentity`, `SequenceMembers`, `required_member_names`, `discover_sequences` |
| [src/pipeline/media.py](src/pipeline/media.py) | Bounded source decode, deterministic rendering, encoding, and probing. — `resize_rgb`, `scan_depth_invalid_ratios`, `scan_rgb_motion_scores`, `decode_video_indices` |
| [src/pipeline/contract.py](src/pipeline/contract.py) | Frozen Task_415 EventKitchen alignment, census, and rendering contract. — `canonical_json`, `sha256_bytes`, `prompt_bytes`, `prompt_digest` |
| [src/pipeline/event_stream.py](src/pipeline/event_stream.py) | Memory-bounded exact slicer for the publisher DSEC-style LeftEvent stream. — `EventStream`, `close`, `count`, `counts_for_depth_clock` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_415`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/compare_reproduction.py](scripts/compare_reproduction.py); from the exported task directory, inspect its options with:

```bash
python scripts/compare_reproduction.py --help
```

| Entry option | Role |
| --- | --- |
| `--primary` (required) | See the argument declaration for its exact accepted value |
| `--reproduction` (required) | See the argument declaration for its exact accepted value |
| `--expected-commit` (required) | Actual producing checkout identity |
| `--output` (required) | Destination for samples or a generation record |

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

Media constants declared by this source: `FRAME_COUNT: 81`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/__init__.py](tests/__init__.py), [tests/test_builder_identity.py](tests/test_builder_identity.py), [tests/test_checkout_identity.py](tests/test_checkout_identity.py). Their scope includes actual frame routing is rgb input event reference; role swap never pads or repeats a missing frame; clean exact commit and dirty refusal. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
