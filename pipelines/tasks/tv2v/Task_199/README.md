# Dashcam video compression artifact removal

**“Remove H.264 compression artifacts from dashcam video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_199` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-199) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | BDD100K via SpicyqSama007/nltk_data |
| Pipeline version | `0.3.0` |
| Final data inventory | 43,806 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Remove H.264 compression artifacts, including blockiness, ringing, and banding, while preserving the exact scene content, motion, colors, 1280x720 resolution, frame order, and timing.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_199
```

## Task definition

Preserve the original driving scene and temporal alignment. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove H.264 compression artifacts while preserving the original video content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The BDD100K source inventory fixes video candidates. Deterministic aligned compression/restoration construction produces the degraded input and source target, with bounded source access and content checks.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Generate deterministic aligned dashcam compression-restoration pairs. — `SourceRecord`, `Candidate`, `RangeReadAudit`, `S3RangeReader` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | `resolve_pipeline_commit` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_199`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-cache-dir` (required) | Prepared input, model or cache location required by this implementation |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--inventory-json` | Task-specific source/selection identity file |
| `--source-mode` | Use full local archives or exact-VersionId S3 ranged ZIP access. |
| `--allow-partial-inventory` | Task-specific source/selection identity file |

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

Media constants declared by this source: `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes relies on default autorotation without version specific option; x264 vui explicitly binds complete bt709 limited contract. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
