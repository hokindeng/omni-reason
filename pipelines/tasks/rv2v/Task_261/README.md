# Masked visual action conditioned video generation

**“Reconstruct a complete RGB robot interaction from its masked visual action and first-frame appearance reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_261` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Structure-conditioned Visual Reconstruction (`X4`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-261) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 3,484 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Reconstruct a complete RGB robot interaction from its masked visual action and first-frame appearance reference.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_261
```

## Task definition

Keep the robot motion aligned with the masked input and reconstruct the objects and scene represented by the initial RGB reference. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reconstruct full RGB video with the corresponding object interactions from the initial RGB appearance and a robot-motion video on a gray background.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The implementation binds Task264 masked-action samples and DROID metadata. It normalizes the action description, decodes the reference image, retains the paired source media and verifies full media decoding and sample identity.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | Task 261 source binding, sidecar construction, and media checks. — `task264_sample_id`, `task261_sample_id`, `normalize_action`, `build_prompt` |
| [scripts/generate.py](scripts/generate.py) | Generate the eight-sample Task 261 sample Validation locally on the VM. — `require_clean_head`, `generate_one` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_261`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--selection-manifest` (required) | Task-specific source/selection identity file |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--pipeline-commit` (required) | Actual producing checkout identity |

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

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes sample id mapping; prompt contains normalized action. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
