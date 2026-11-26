# OGBench cube goal conditioned manipulation rollout

**“Continue robot manipulation until cubes reach the configuration shown in the goal reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_455` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Goal- & Instruction-conditioned Action Generation (`D2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-455) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | LeWM OGBench Cube single expert |
| Pipeline version | `1.0.0` |
| Final data inventory | 5,650 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Continue the robot manipulation shown in the input video so that the cube reaches the goal configuration shown in the reference image.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_455
```

## Task definition

Keep the rollout continuous with the input and consistent with the requested arrangement. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue robot-arm manipulation toward the target reference image so the blocks reach the specified configuration.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The OGBench cube pipeline selects source HDF5 episodes, writes a goal image and paired video windows, and audits their source-frame agreement, media contract and resume identities.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Atomic, resumable Task 455 sample generation. — `generate_sample` |
| [src/pipeline/source.py](src/pipeline/source.py) | HDF5 schema validation and deterministic Task 455 candidate planning. — `SourceLayout`, `Candidate`, `canonical_json`, `sha256_canonical` |
| [src/pipeline/media.py](src/pipeline/media.py) | Deterministic H.264 writing, decoding, and source-frame agreement checks. — `MediaInfo`, `write_video`, `read_video`, `assert_media_contract` |
| [src/pipeline/audit.py](src/pipeline/audit.py) | Complete local RV2V payload, Metadata, media, identity, and resume audit. — `canonical_inventory`, `audit_output_set` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 455 constants. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_455`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-h5` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--source-report` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--selection` | Task-specific source/selection identity file |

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

Reference paths declared by this source: `reference/final_state.png`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes frame split uses left history and one exact goal; generation is canonical and resumable. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
