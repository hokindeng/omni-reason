# Robot table manipulation prediction

**“Continue an observed robot manipulation according to the instruction.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_131` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Goal- & Instruction-conditioned Action Generation (`D2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-131) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | lerobot/robotwin_unified |
| Pipeline version | `0.4.0` |
| Final data inventory | 27,486 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Continue an observed robot manipulation according to the instruction.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_131
```

## Task definition

Continue the same episode into the requested tabletop action while preserving scene and action context. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the observed robot video to complete the instructed manipulation of tabletop objects.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source adapter aligns episodes and candidate windows. Instruction screening, arm-phase landmarks and split selection determine the observed prefix and target continuation; generation audits source alignment before rendering.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `TaskPipeline`, `iter_candidates`, `audit_source_alignment`, `audit_candidates` |
| [src/pipeline/source.py](src/pipeline/source.py) | `RawRepository`, `episodes`, `tasks`, `actions_and_task` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig` |
| [src/pipeline/models.py](src/pipeline/models.py) | `EpisodeRecord`, `ArmPhaseLandmarks`, `SplitLandmarks`, `PromptResult` |
| [src/pipeline/prompting.py](src/pipeline/prompting.py) | `normalize_instruction`, `build_prompt` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_131`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` (required) | Destination for samples or a generation record |
| `--cache-root` (required) | Prepared input, model or cache location required by this implementation |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-alignment-audit` | Prepared input, model or cache location required by this implementation |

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

Included checks: [tests/test_contract.py](tests/test_contract.py). Their scope includes prompt normalization; scope screen. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
