# Bimanual manipulation process panel

**“Identify each robot hand's interaction object and grasp state in a synchronized multiview scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_328` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Contact & Interaction States (`M3`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-328) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | nvidia/video-to-data-robot-dexterity-task-library-and-dataset |
| Pipeline version | `1.0.0` |
| Final data inventory | 70,720 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Identify each robot hand's interaction object and grasp state in a synchronized multiview scene.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_328
```

## Task definition

Select the corresponding entries in the process panel without changing the underlying manipulation video. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

Anatomical handedness follows the limb from shoulder to hand, including crossed arms; screen position is not handedness. GRASPING requires a visible wrap or pinch, while touch or proximity alone is NOT GRASPING. Each hand selects one displayed object and one state; both hands may select the same object.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use synchronized multiview video to determine each robot hand's interaction object and grasp state, marking the corresponding checkboxes in the original video's panel.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A frozen source selection binds the raw RGB windows. The panel renderer creates blank and answered layouts; the generator composites these with the video and prepares synchronized reference views.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 328 contract constants. |
| [src/pipeline/panel.py](src/pipeline/panel.py) | Deterministic blank and answer-panel renderer for Task 328. — `validate_annotation`, `render_panel`, `compose`, `exercise_layout` |
| [scripts/generate.py](scripts/generate.py) | Create or resume Task 328 Metadata 1.0 samples from pinned Raw RGB. — `canonical_json`, `sha256_bytes`, `run`, `require_clean_commit` |

The 80-frame, 30 FPS Input and Target are 1024 × 512 composites: the native 512 × 512 ego view on the left and a blank or completed panel on the right. The synchronized 512 × 512 external reference resolves hand/object visibility. No force, torque, phase or 3D label is produced.

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_328`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--selection` (required) | Task-specific source/selection identity file |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--expected-commit` (required) | Actual producing checkout identity |

The source census contains 70,720 episode units under the six-camera eligibility rule. The retained README's original scope was bounded Validation; do not infer that the original full-production entry is supported from that census count alone.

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

Media constants declared by this source: `NUM_FRAMES: 80`, `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

The retained `DATA_MANIFEST.md` refers to a historical
`verification/source_census.json` that is not included in the source or optional
resource package. It is not required to read the released task samples; do not
assume this checkout contains every original production-run artifact.

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes prompt is frozen; panel layout and source region. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
