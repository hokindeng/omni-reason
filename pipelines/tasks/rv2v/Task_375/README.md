# Prompt conditioned robot subgoal progress visualization

**“Track a robot's semantic subgoal progress using a visual and textual task reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_375` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-375) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `3.5.0` |
| Final data inventory | 149,398 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Use the VIMA multimodal prompt shown in the Reference image to interpret this robot-task rollout. Add an English task-progress annotation only to the neutral status band below the robot scene. Preserve every captured Input frame in its exact order, keep the robot scene unchanged, show exactly one current semantic subgoal at a time, advance progress only when simulator goal state advances, and keep repeated attempts on the same stage. Do not cover, crop, loop, reorder, drop, or interpolate any Input frame.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_375
```

## Task definition

Preserve the execution and add the appropriate English progress labels as subgoals are reached. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

Input and Target retain every native replay capture in order. Only the bottom status band changes; the 960 × 120 resolved multimodal prompt is a separate PNG reference. Repeated oracle attempts remain on the same semantic subgoal.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the image-and-text task reference to track semantic subgoals in robot execution video and overlay English progress annotations.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The pipeline verifies locked VIMA dependencies and source inventories, replays real VIMA-Data oracle trajectories, and derives progress annotations from that replay while retaining the task's visual reference.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic real VIMA-Data oracle replay and progress annotation. — `canonical_json`, `stable_symbol`, `stable`, `stable_digest` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 375 real VIMA-Data replay contract. — `output_frame_rate`, `phase_labels` |
| [scripts/generate.py](scripts/generate.py) | `write_create_only`, `invocation_record` |

The pipeline uses released seeds and oracle actions, not a learned VIMA policy. It independently requires successful replay, giving 149,451 eligible records from the 150,000-candidate inventory. It preserves all captured states, uses 15 FPS when possible and raises FPS only to cap duration at 10 seconds. Progress labels are this task's annotation policy, not upstream VIMA phase ground truth.

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_375`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--data-root` (required) | Prepared input, model or cache location required by this implementation |
| `--source-archive` (required) | Prepared input, model or cache location required by this implementation |
| `--vima-bench-root` (required) | Prepared input, model or cache location required by this implementation |
| `--vima-bench-archive` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--source-manifest` | Task-specific source/selection identity file |
| `--population-inventory` | Task-specific source/selection identity file |
| `--selection-file` | Task-specific source/selection identity file |
| `--source-extraction-report` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--invocation-output` | Destination for samples or a generation record |

Use the pinned Python 3.9 environment and VimaBench commit 97e0af11e126fd477c9d81eeabfb6c739021c680. Restore the population and fresh-replay eligibility inventories, exact source archive, extraction report and runtime archive before generation. Trusted VIMA pickle loading requires the explicit --allow-trusted-vima-pickle flag on an isolated worker. The runtime preserves released XYZ values via a validation-schema compatibility shim; unpinned graphics stacks may change rendering.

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

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes population ordinals cover all three families; first n is deterministic and counts skipped candidates. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

The original task documentation identifies VIMA-Data as CC BY 4.0 and VimaBench code as MIT; those original conditions are retained. Dataset revision: f35cee89382278b8d63d6d6f9c27cfeda3deb3f5.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
