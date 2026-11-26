# Video motion deblurring

**“Remove motion blur while retaining the scene and its motion.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_130` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-130) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.0.0-gate-b` |
| Final data inventory | 333 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Remove motion blur from this video and restore a sharp video. Preserve the original scene content, camera trajectory, subject motion, frame order, timing, framing, resolution, colors, textures, and illumination; do not stabilize, crop, recolor, retime, add, or remove anything.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_130
```

## Task definition

Preserve correspondence with the original sharp target over the complete selected sequence. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove motion blur while preserving the original scene and motion sequence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source adapter verifies canonical paired archives and discovers complete natural sequences. Bounded ZIP access supplies the paired frames; generation encodes them and runs media diagnostics and resume checks.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic complete-sequence Task 130 sample pipeline. — `TaskPipeline`, `inventory`, `selected`, `validate_existing` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Canonical Raw ZIP verification and complete natural-sequence discovery. — `Candidate`, `DatasetArchives`, `stable_key`, `source_width` |
| [src/pipeline/audit.py](src/pipeline/audit.py) | Automated media diagnostics for local or materialized Task 130 samples. — `audit_sample`, `audit_samples` |
| [src/pipeline/config.py](src/pipeline/config.py) | `ArchiveSpec`, `PipelineConfig`, `validate` |
| [src/pipeline/s3zip.py](src/pipeline/s3zip.py) | Seekable cached S3 object reader for bounded ZIP member access. — `S3RangeFile`, `readable`, `seekable`, `tell` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_130`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Directory containing the four canonical ZIPs |
| `--range-cache-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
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

Media constants declared by this source: `FPS: 15`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
