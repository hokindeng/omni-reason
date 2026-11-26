# Appearance reference guided skeletal animation

**“Animate the referenced character according to a skeleton timeline from the specified new viewpoint.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_497` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Structure-conditioned Visual Reconstruction (`X4`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-497) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | UniML3D Objaverse animation with publisher renders |
| Pipeline version | `1.2.1` |
| Final data inventory | 20,764 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/config.py](src/config.py):

> Use the complete pose-and-action timeline in the skeleton Input video to animate the character shown in the three static appearance References. The Input and requested Target intentionally use different camera viewpoints: the Input is a skeletal-motion render from its publisher camera, while the Target must use the publisher's front material-render camera (v000). Do not preserve, copy, or imitate the Input camera viewpoint. Preserve the Reference character's identity and materials, render it from the front Target view, and keep the provided Input frame count, frame rate, poses, and action timing exactly aligned. Motion description: {caption}

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_497
```

## Task definition

Preserve the skeleton's action timing while matching the reference appearance and camera. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Transfer the skeleton timeline to the reference character and generate animation from the specified new camera viewpoint.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The UniML3D implementation uses paired publisher skeleton and material renders. A canonical action-window policy selects aligned frames; generation checks raw receipts and assembles the corresponding character/reference sample.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | Create canonical RV2V samples from paired publisher skeleton/material renders. — `probe_video`, `validate_task_sample`, `generate_one` |
| [src/config.py](src/config.py) | Frozen Task_497 identity and source contract. |
| [src/timeline.py](src/timeline.py) | Canonical frame-window policy for Task_497 source actions. — `canonical_windows`, `canonical_window` |
| [scripts/generate.py](scripts/generate.py) | Manifest-driven, clean-commit, create-only Task_497 generation. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_497`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--raw-receipts` (required) | Destination for samples or a generation record |
| `--output` (required) | Destination for samples or a generation record |
| `--commit` (required) | Actual producing checkout identity |
| `--deadline` (required) | See the argument declaration for its exact accepted value |
| `--outcomes` (required) | See the argument declaration for its exact accepted value |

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

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes complete sample and resume; source under ten frames is rejected. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
