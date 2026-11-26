# Language robot video matching visualization

**“Select the one robot-action video matching the instruction shown in the reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_383` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Grounding, Matching & Relations (`P2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-383) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | DROID droid_100/1.0.0 face-blurred RLDS |
| Pipeline version | `0.2.0` |
| Final data inventory | 39,976 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Using the natural-language Reference, identify the single candidate video that correctly performs the specified robot instruction. Preserve all four candidates, their A-D arrangement, frame order, and duration; mark only the matching window with a green border and MATCH label.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_383
```

## Task definition

Mark the matching window among four candidates without changing their actions. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify the unique match among four robot-action videos using the natural-language instruction in the reference image and mark its window.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

DROID source locks and normalized language annotations define candidate groups. The pipeline extracts synchronized display clips, renders an instruction card and paired four-window displays, then binds the result to sample metadata.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/full_generator.py](src/pipeline/full_generator.py) | `clip_path`, `validate_clip`, `write_clip`, `read_clip` |
| [src/pipeline/generator.py](src/pipeline/generator.py) | `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | `sha256_json`, `load_design`, `validate_design`, `verify_raw_root` |
| [src/pipeline/render.py](src/pipeline/render.py) | `instruction_card`, `render_pair` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_383`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--manifest` | Task-specific source/selection identity file |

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

Media constants declared by this source: `FPS: 15`, `FRAME_COUNT: 120`, `WIDTH: 704`, `HEIGHT: 424`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_full_design.py](tests/test_full_design.py), [tests/test_full_generator.py](tests/test_full_generator.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes assignment is deterministic and balanced; full task allowlist is explicit and conservative; clip cache round trip is identity bound; corrupt clip fails closed. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
