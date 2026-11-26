# Outdoor video dehazing

**“Remove outdoor haze and restore the time-aligned clear scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_132` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Weather & Visibility Restoration (`R5`) |
| Observed scene domains | Human activities and interaction (`HUM`); Nature and Earth observation (`ENV`); Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-132) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | HazeWorld five-source outdoor subset |
| Pipeline version | `1.0.1` |
| Final data inventory | 2,924 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Remove the haze from this outdoor video and restore the aligned clear scene while preserving camera motion, frame order, timing, framing, colors, textures, objects, and all other scene content.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_132
```

## Task definition

Preserve geometry, content and motion across the paired hazy and clear sequence. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Dehaze outdoor video to recover a clear scene aligned with the original sequence in space and time.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Source lineage staging and an immutable inventory define paired raw assets. The pipeline selects candidates, renders aligned videos and validates sample/media identities through its source and output adapters.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `GenerationResult`, `TaskPipeline`, `to_json`, `selected` |
| [src/pipeline/source.py](src/pipeline/source.py) | `sequence_digest`, `Variant`, `Lineage`, `Candidate` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [src/pipeline/raw_stager.py](src/pipeline/raw_stager.py) | `LineageDescriptor`, `discover_lineages`, `build_lineage_package`, `RawStager` |
| [src/pipeline/s3_store.py](src/pipeline/s3_store.py) | `ObjectRecord`, `split_s3_uri`, `file_sha256`, `S3Store` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_132`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-inventory` (required) | Task-specific source/selection identity file |
| `--raw-cache-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--audit-output` | Destination for samples or a generation record |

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

Media constants declared by this source: `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
