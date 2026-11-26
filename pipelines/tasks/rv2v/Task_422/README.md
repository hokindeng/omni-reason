# Reference guided cross wrist garment manipulation view translation

**“Translate a garment-manipulation video to the opposite wrist-camera view using a synchronized overhead reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_422` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Cross-Camera & Projection Conversion (`V2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-422) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | lehome/dataset_challenge_merged |
| Pipeline version | `0.1.0` |
| Final data inventory | 2,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Translate a garment-manipulation video to the opposite wrist-camera view using a synchronized overhead reference.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_422
```

## Task definition

Preserve both arms' actions, garment state and temporal alignment across the paired viewpoints. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the synchronized overhead reference to convert a bimanual cloth-folding video into the opposite wrist-camera view.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The lehome source inventory fixes camera-pair candidates. Generation resolves the synchronized source windows and task-specific prompt, then verifies or writes the resulting input, reference and target sample.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | `canonical_sha256`, `build_inventory`, `select_gate_b`, `validate_inventory` |
| [core/sample.py](core/sample.py) | Build and byte-verify canonical Task 422 RV2V samples. — `probe`, `extract`, `verify_existing_sample`, `build_sample` |
| [src/pipeline/config.py](src/pipeline/config.py) | `prompt_for` |
| [scripts/generate.py](scripts/generate.py) | Generate or byte-verify deterministic Task 422 Validation/Full samples. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_422`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--inventory` (required) | Task-specific source/selection identity file |
| `--output-root` (required) | Destination for samples or a generation record |
| `--stage` (required) | Execution mode defined by the original entry |
| `--producing-commit` (required) | Actual producing checkout identity |
| `--audit-output` (required) | Destination for samples or a generation record |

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

Reference paths declared by this source: `reference/reference_video.mp4`.

Media constants declared by this source: `WIDTH: 640`, `HEIGHT: 480`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_inventory.py](tests/test_inventory.py), [tests/test_sample.py](tests/test_sample.py). Their scope includes complete bidirectional inventory and gate b; rejects tampered source inventory; builds reference video sample and detects drift. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
