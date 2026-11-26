# Pldm tworooms goal conditioned rollout

**“Continue two-room navigation toward a referenced goal through the doorway center.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_470` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Goal- & Instruction-conditioned Action Generation (`D2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-470) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | quentinll/lewm-tworooms |
| Pipeline version | `0.3.0` |
| Final data inventory | 3,707 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Continue the Two-Rooms navigation from the history video using the single canonical shortest route: move in a straight line to the exact center of the doorway, then in a straight line to the achieved goal state shown in the reference image, at constant speed. Return only that future scene and end exactly at the referenced goal state.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_470
```

## Task definition

Follow the task's two-segment, constant-speed path while preserving continuity with the observed history. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the reference goal to continue the two-room navigation history along a constant-speed, two-segment straight path through the doorway center.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The LEWM Two-Rooms loader binds HDF5 data and achieved-goal candidates. Deterministic video/PNG rendering and semantic checks enforce the goal-conditioned trajectory and reference identity.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic achieved-goal Two-Rooms video rollout pipeline for Task 470. — `GenerationConfig`, `GoalConditionedTwoRoomsPipeline`, `validate`, `generate_one` |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | Content-addressed source and candidate inventories for Task 470. — `canonical_digest`, `load_source_inventory`, `Candidate`, `CandidateInventory` |
| [src/pipeline/source.py](src/pipeline/source.py) | Read and validate the pinned LeWM Two-Rooms HDF5 source. — `FrameBundle`, `sha256_array`, `validate_source_provenance`, `validate_source_inventory_record` |
| [src/pipeline/media.py](src/pipeline/media.py) | Deterministic MP4 encoding and semantic media validation for Task 470. — `VideoFacts`, `DecodedVideo`, `ImageFacts`, `write_video` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 470 source identity and task contract. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_470`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-hdf5` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--source-inventory` | Task-specific source/selection identity file |
| `--candidate-inventory` | Task-specific source/selection identity file |
| `--source-provenance` | Prepared input, model or cache location required by this implementation |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--audit-output` | Destination for samples or a generation record |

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

Media constants declared by this source: `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes input contract has no goal panel; canonical route is unique and exact. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
