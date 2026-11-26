# Reference guided UCF101 video colorization

**“Colorize grayscale video using its color reference image.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_592` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Photometric & Color Correction (`R4`) |
| Observed scene domains | Sports and exercise (`SPT`); Human activities and interaction (`HUM`); Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-592) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 12,344 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Colorize grayscale video using its color reference image.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_592
```

## Task definition

Keep object and background colors consistent during motion while preserving the input geometry and timing. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Colorize grayscale video using the color reference while keeping object and background colors consistent during motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The UCF101 runtime binds source objects, decodes the original color media and constructs grayscale conditioning plus reference imagery. Deterministic encoding and source identity checks connect the color target to the same clip.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/runtime.py](src/pipeline/runtime.py) | Deterministic, local-output generation from immutable Raw objects. — `canonical`, `clean_commit`, `probe`, `decode` |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_592`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/prepare_sources.py](scripts/prepare_sources.py); from the exported task directory, inspect its options with:

```bash
python scripts/prepare_sources.py --help
```

| Entry option | Role |
| --- | --- |
| `--output` (required) | Destination for samples or a generation record |
| `--raw-archive` (required) | Prepared input, model or cache location required by this implementation |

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

Included checks: [tests/test_frozen_contract.py](tests/test_frozen_contract.py). Their scope includes manifest identity and nonduplicate ids; group partitions never leak. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
