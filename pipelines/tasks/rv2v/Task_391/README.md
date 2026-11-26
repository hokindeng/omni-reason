# Language grounded multi object grasp video generation

**“Continue a reach-and-grasp sequence toward the named tabletop object using another camera view.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_391` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Goal- & Instruction-conditioned Action Generation (`D2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-391) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | DexYCB-20210415 |
| Pipeline version | `1.0.0` |
| Final data inventory | 3,116 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Continue a reach-and-grasp sequence toward the named tabletop object using another camera view.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_391
```

## Task definition

Maintain the same person, object and temporal continuation through grasp and lift. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use another viewpoint as reference to continue the person reaching for the specified tabletop object, grasping it and lifting it.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The DexYCB adapter enumerates sequences, analyzes grasp events and object visibility, then chooses a complementary reference camera. The generator encodes input/continuation clips and validates the five-part sample.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task_391 reference-guided, language-grounded DexYCB continuation pipeline. — `PipelineConfig`, `GraspPipeline`, `reference_for`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | Deterministic DexYCB sequence, event, and complementary-camera pairing. — `CandidateExclusion`, `Candidate`, `SequencePlan`, `Visibility` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/contracts.py](src/pipeline/contracts.py) | RV2V media encoding, five-part publication, and task validation. — `encode_frames`, `probe_video`, `validate_sample`, `publish_sample` |
| [scripts/generate.py](scripts/generate.py) | `parse_ordinals`, `validate_formal_selection_result` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_391`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dataset-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--selection-manifest` | Task-specific source/selection identity file |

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

Reference paths declared by this source: `reference/alternate_view.mp4`.

Media constants declared by this source: `FPS: 30`, `WIDTH: 512`, `HEIGHT: 384`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_task391_contract.py](tests/test_task391_contract.py), [tests/test_task391_run_identity.py](tests/test_task391_run_identity.py). Their scope includes frozen media windows are strictly sub 81; prompt is natural visual language without position; registration derives run and prefix from frozen identity; registration rejects identity tampering. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
