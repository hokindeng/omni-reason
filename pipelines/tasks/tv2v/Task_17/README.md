# Billiard trajectory prediction

**“Continue billiard-ball trajectories through wall reflections and ball collisions.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_17` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Scene & Process Continuation (`D1`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-17) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `0.4.0` |
| Final data inventory | 2,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Continue the billiard-ball trajectories, including cushion bounces and ball collisions.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_17
```

## Task definition

Remain continuous with the observed dynamics and preserve the same table and balls. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue observed billiard-ball trajectories, accounting for wall rebounds and collisions between balls.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SimB adapter reads deterministic train/test HDF5 records, defines canonical candidate positions and splits, and converts observed/future frames into paired videos. Raw S3 retrieval is a separate explicit cache-backed path.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic SimB train/test HDF5 to canonical TV2V conversion. — `SourceFormatError`, `Candidate`, `GenerationSummary`, `split_count` |
| [src/pipeline/config.py](src/pipeline/config.py) | Stable Task 17 task-level constants. — `canonical_sample_position`, `canonical_sample_id`, `canonicalize_splits` |
| [src/pipeline/raw_s3.py](src/pipeline/raw_s3.py) | Explicit, cache-backed retrieval of the verified Task 17 Raw S3 objects. — `RawS3Error`, `RawS3Materialization`, `normalize_s3_prefix`, `materialize_raw_s3` |
| [scripts/generate.py](scripts/generate.py) | Standard command-line entry point for the Task 17 SimB pipeline. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_17`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` (required) | Destination for samples or a generation record |
| `--raw-root` | Directory containing SimB train.hkl and test.hkl; no data is downloaded automatically. |
| `--raw-s3-prefix` | See the argument declaration for its exact accepted value |
| `--raw-cache-dir` | Local cache for --raw-s3-prefix downloads; S3 mode requires this path. |
| `--num-samples` | Generate only the first N deterministic candidates. Existing valid candidates count toward N and are skipped. |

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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
