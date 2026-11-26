# Reference guided progressive makeup transfer

**“Transfer reference makeup progressively onto the subject while preserving identity and pose.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_479` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Style, Lighting & Weather Appearance (`E2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-479) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.3.0` |
| Final data inventory | 2,184 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Apply the reference makeup progressively: first the eye makeup, then the lip makeup, then reveal the remaining makeup and complexion result from left to right. Preserve identity and pose.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_479
```

## Task definition

Apply the specified temporal and spatial progression without replacing the subject or changing the underlying pose. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Progressively transfer the reference makeup in the specified spatial and temporal order while preserving the person's identity and pose.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Selection fixes source and reference identities. A task-scoped transfer cache binds model inputs and outputs; progressive-frame construction and encoding turn the transfer into paired video, with a durable guard around paid inference attempts.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/media.py](src/pipeline/media.py) | `read_rgb`, `progressive_frames`, `encode_video` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/inference_cache.py](src/pipeline/inference_cache.py) | Task-scoped, create-only transfer cache and durable paid-call guard. — `cache_key`, `reserve_attempt`, `read_transfer`, `write_transfer` |
| [src/pipeline/selection.py](src/pipeline/selection.py) | `validate_selection_rows` |
| [scripts/generate.py](scripts/generate.py) | `probe_video`, `build_pipeline`, `validate_existing` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_479`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.lock.txt](requirements.lock.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--selection` (required) | Task-specific source/selection identity file |
| `--art-root` (required) | Prepared input, model or cache location required by this implementation |
| `--model-root` (required) | Prepared input, model or cache location required by this implementation |
| `--lora` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--source-uri` (required) | Prepared input, model or cache location required by this implementation |
| `--report` (required) | Destination for samples or a generation record |
| `--transfer-cache` (required) | Prepared input, model or cache location required by this implementation |
| `--inference-ledger` (required) | See the argument declaration for its exact accepted value |
| `--max-new-art-calls` (required) | See the argument declaration for its exact accepted value |

This original pipeline has model/checkpoint and inference-cache prerequisites, and includes a guard for paid calls. Read the entry and cache contract before enabling generation; a successful import is not an executed makeup transfer.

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

Media constants declared by this source: `WIDTH: 512`, `HEIGHT: 512`, `FPS: 24`, `FRAME_COUNT: 81`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_inference_cache.py](tests/test_inference_cache.py), [tests/test_media.py](tests/test_media.py), [tests/test_selection.py](tests/test_selection.py). Their scope includes cache exact rgb and no overwrite; ledger counts failed attempts and cannot reset on retry; stage order and final identity; every pixel is monotonic. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
