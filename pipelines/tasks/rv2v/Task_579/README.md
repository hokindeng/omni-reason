# Rgb with first frame object reference to publisher mask overlay

**“Propagate the region highlighted in the first-frame reference through the video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_579` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`); Human activities and interaction (`HUM`); Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-579) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 41,727 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline.py](src/pipeline.py):

> Using the highlighted object in the reference image, overlay its visible region in every frame of the input video with a semi-transparent magenta mask. Preserve the original RGB scene, timing and frame order.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_579
```

## Task definition

Overlay the requested magenta mask while preserving the original RGB content and tracked region identity. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Propagate the highlighted selection in the reference image across the video and overlay a semitransparent magenta mask.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The adapter retrieves pinned archive members and publisher masks. Streaming mask access avoids loading whole arrays; generation overlays source annotations and ensures future masks are absent from the first-frame reference. No segmentation-model inference is used.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | Complete natural RGB segments -> publisher object-mask overlays. — `record_digest`, `probe`, `extract_mask`, `overlay` |
| [src/ingest.py](src/ingest.py) | Bounded pinned archive-member acquisition and create-only versioned Raw retention. — `Budget`, `fetch_range`, `fetch_member`, `retain` |
| [scripts/generate.py](scripts/generate.py) | Manifest-controlled single-writer generation; same entry point for Pilot and Full. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_579`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--raw-receipts` (required) | Destination for samples or a generation record |
| `--output` (required) | Destination for samples or a generation record |
| `--scratch` (required) | See the argument declaration for its exact accepted value |
| `--commit` (required) | Actual producing checkout identity |
| `--deadline` (required) | See the argument declaration for its exact accepted value |
| `--outcomes` (required) | See the argument declaration for its exact accepted value |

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

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_census.py](tests/test_census.py), [tests/test_ingest.py](tests/test_ingest.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes duration order and exclusive endpoint; heldout url alias is blocked; cached crc rejects corruption without fetch; directory traversal rejected before io. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
