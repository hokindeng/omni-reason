# Multi person keyframe action snapshot visualization

**“Annotate a focal person's action at selected frames and maintain a snapshot dashboard.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_389` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-389) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 2,500 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Annotate a focal person's action at selected frames and maintain a snapshot dashboard.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_389
```

## Task definition

Use the person and layout reference to choose the correct subject and preserve the requested dashboard arrangement. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use person and layout references to annotate the focal person's action at specified frames and maintain a snapshot dashboard on the right.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Full materializer retains 2,500 frozen sample IDs and copies input/target bytes from immutable TV2V staging without encoding media. It derives the prompt from metadata, assembles the RV2V reference and emits an allowlisted metadata record that excludes target-only annotation answers.

| Implementation | What to inspect |
| --- | --- |
| [scripts/generate_full.py](scripts/generate_full.py) | Deterministic RV2V Full materializer for Task 389. — `load_metadata`, `prompt_for`, `frozen_manifest`, `materialize_one` |
| [scripts/generate_validation.py](scripts/generate_validation.py) | `ident` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_389`. Its original location settings are `__OMNI_TASK389_WORKSPACE__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with the dependency files included with this task and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate_full.py](scripts/generate_full.py); from the exported task directory, inspect its options with:

```bash
PYTHONPATH=. python scripts/generate_full.py --help
```

| Entry option | Role |
| --- | --- |
| `--metadata-root` (required) | Prepared input, model or cache location required by this implementation |
| `--media-root` (required) | Prepared input, model or cache location required by this implementation |
| `--staging` (required) | Destination for samples or a generation record |
| `--approved-manifest` (required) | Task-specific source/selection identity file |
| `--producing-commit` (required) | Actual producing checkout identity |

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

Included checks: [tests/test_full_producer.py](tests/test_full_producer.py), [tests/test_rv2v_contract.py](tests/test_rv2v_contract.py). Their scope includes prompt is metadata deterministic and no dataset terms; manifest order contract; prompt has no dataset internal terms; vocabulary excludes weak ids. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
