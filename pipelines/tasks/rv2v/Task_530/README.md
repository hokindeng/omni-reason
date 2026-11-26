# Query cell descendant lineage tracking video

**“Track a queried cell and its descendants after division.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_530` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-530) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | Cell Tracking Challenge / Fluo-N2DL-HeLa |
| Final data inventory | 29,261 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/config.py](src/config.py):

> The reference image is the first frame of the input video with one cell circled in cyan. Use that circle to identify the cell to track. Return the entire input video with a cyan circular outline centered on that cell in every frame, starting from the first frame. Whenever it divides, replace the mother's outline with one outline on each daughter, then continue marking all subsequent descendants in the same way. Do not mark unrelated cells. Use the same cyan color, circle size, and outline style as in the reference image throughout. Preserve the original scene, frame order, frame count, and playback timing. Do not prepend the reference image, add text or lineage-dependent colors, or invent new biological events.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_530
```

## Task definition

Keep a consistent cyan-circle annotation on the query lineage while preserving the original cellular video. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Track the cell circled in the first-frame reference and its division descendants, overlaying uniformly cyan circles on each original frame.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Cell Tracking Challenge adapters bind versioned sequences and lineage annotations. A division-anchor census avoids redundant sliding-window queries; rendering follows the active descendant lineage and produces a first-frame query reference.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | Bounded local sample preparation; no upload, Full mode or claimed human PASS. — `load_candidates`, `choose`, `catalog_paths`, `generate` |
| [src/multisource.py](src/multisource.py) | Version-bound CTC adapters; offline generation, no cloud writes. — `canonical`, `load_catalog`, `Adapter`, `active_lineage` |
| [src/source.py](src/source.py) | Official CTC lineage and pinned local source decoding; no pseudo-labels. — `Sequence`, `parse_tracks`, `family_of`, `gray_image` |
| [src/render.py](src/render.py) | Fixed, deterministic H.264 rendering matching the accepted preview. — `encode_video` |
| [src/census.py](src/census.py) | One deterministic query per division anchor; no sliding-window inflation. — `branch_problem`, `enumerate_windows`, `rejection_from_metrics`, `marker_is_connected` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_530`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-cache` (required) | Prepared input, model or cache location required by this implementation |
| `--output` (required) | Destination for samples or a generation record |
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

Media constants declared by this source: `FPS: 6`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_census.py](tests/test_census.py), [tests/test_multisource.py](tests/test_multisource.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes one window per parent not sliding; recursive extension; exact division and recursive daughters; missing daughter fails. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
