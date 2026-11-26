# Reference guided robot cycle timing normalization

**“Normalize a robot cycle's local timing using a reference execution.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_339` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Annotation, Behavior & Synchronization Correction (`Q5`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-339) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.5.0-full-semantic-max` |
| Final data inventory | 11,556 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Normalize a robot cycle's local timing using a reference execution.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_339
```

## Task definition

Correct local speed changes and freezes while retaining the original action content and total duration. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the reference video's relative rhythm to repair local speed changes and freezes in robot manipulation video while preserving the actions and total duration.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source selection fixes real episode segments. A frame mapping defines local timing changes and phase correspondence; the generator encodes the mapped input/reference/target and records the timing identities for validation.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/generation.py](src/pipeline/generation.py) | Deterministic real-source generation for Task 339. — `canonical_sha256`, `resolve_clean_commit`, `sample_segment`, `build_mapping` |
| [scripts/generate_full.py](scripts/generate_full.py) | Generate the frozen Task 339 strict-semantic Full manifest. — `write_new_json`, `verify_reviewed_checkout`, `load_full_manifest`, `sample_id` |
| [scripts/generate.py](scripts/generate.py) | Task 339 formal-Validation generation entry point. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_339`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` (required) | Root containing the frozen dataset paths declared by the selection |
| `--output-root` (required) | Destination for samples or a generation record |
| `--selection` | Task-specific source/selection identity file |
| `--source-inventory` | Task-specific source/selection identity file |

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

Reference paths declared by this source: `reference_video.mp4`.

Media constants declared by this source: `FPS: 30`, `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes selection has twelve canonical samples; every mapping is monotonic and preserves identity endpoints. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
