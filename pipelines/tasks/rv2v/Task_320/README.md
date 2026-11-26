# URDF conditioned egocentric human to robot video editing

**“Replace a person's manipulating hands with the specified robot embodiment while preserving the interaction.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_320` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-320) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `1.0.1` |
| Final data inventory | 10,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Replace a person's manipulating hands with the specified robot embodiment while preserving the interaction.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_320
```

## Task definition

Use the provided embodiment reference; retain hand-object relationships, scene content and the source timeline. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the reference image to replace the human hand in manipulation video with the specified robot hand while preserving the original hand-object interaction.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The HandEdit pipeline validates a sealed raw population and reconstructs gap-preserving timelines. It validates the robot reference bundle, including URDF kinematics and recursive assets, then builds paired clips with exact source and reference identities.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_320 identities and namespaces. — `canonical_sample_id` |
| [src/pipeline/raw_contract.py](src/pipeline/raw_contract.py) | Validation for Task_320's strict local-quality Raw population v3.1. — `RawContractError`, `validate_quality_record`, `canonical_source_order` |
| [src/pipeline/reference_contract.py](src/pipeline/reference_contract.py) | Self-contained target-embodiment Reference validation. — `ReferenceContractError`, `load_roster`, `resolve_embodiment`, `stable_mime_type` |
| [src/pipeline/selection.py](src/pipeline/selection.py) | Exact sealed-Raw population binding for Task_320 sample. — `SelectionContractError`, `canonical_json`, `sha256_bytes`, `validate_population_manifest` |
| [src/pipeline/timeline.py](src/pipeline/timeline.py) | Verified, source-aware HandEdit timeline reconstruction. — `TimelineError`, `TimelinePolicy`, `TimelineFrame`, `Timeline` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_320`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate_validation.py](scripts/generate_validation.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate_validation.py --help
```

| Entry option | Role |
| --- | --- |
| `--selection-manifest` (required) | Task-specific source/selection identity file |
| `--reference-root` (required) | Prepared input, model or cache location required by this implementation |
| `--destination-prefix` (required) | See the argument declaration for its exact accepted value |
| `--generation-run-id` (required) | See the argument declaration for its exact accepted value |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--receipt-output` (required) | Destination for samples or a generation record |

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

Media constants declared by this source: `TARGET_FRAME_COUNT: 81`, `TARGET_FRAME_COUNT: 81`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_contract.py](tests/test_contract.py), [tests/test_v32_final_population.py](tests/test_v32_final_population.py). Their scope includes v2 gate b selection enforces near 81 frame contract; gate b selection covers declared strata and distinct references; materialized extra is normalized and verified; rh5dg2 is rejected even if listed. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
