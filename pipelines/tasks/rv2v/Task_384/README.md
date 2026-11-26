# Robot touch contact onset visualization

**“Mark the onset and release of stable contact in a robot interaction as a synchronized four-phase timeline.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_384` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Contact & Interaction States (`M3`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-384) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | VisGel official full vision2touch release |
| Pipeline version | `0.6.0` |
| Final data inventory | 8,883 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Use the supplied Reference only for the general annotation layout, colors, typography, and progress-bar style; its placeholder positions are not an answer for this video. Preserve the complete RGB interaction and infer the first stable robot-object contact interval from the Input. Show PRE-CONTACT, CONTACT ONSET, IN CONTACT, and POST-CONTACT on a timeline, and mark the exact first stable-contact frame and stable-release frame when present.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_384
```

## Task definition

Preserve the original interaction and place contact transitions according to the task's reference display contract. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Preserve the robot-interaction video and locate the first stable-contact and release events on a synchronized four-stage timeline.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VisGel adapter pairs vision and tactile sources. A fixed contact detector identifies transitions; generation renders the reference UI and the corresponding timeline visualization over the paired video.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic five-part RV2V Task 384 generation and validation. — `SourcePair`, `detect_contact`, `validate_packet`, `generate` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 384 source, detector, rendering, and Prompt contract. |
| [src/pipeline/reference_card.py](src/pipeline/reference_card.py) | Render the deterministic, query-answer-free Task 384 UI Reference. — `render_reference_card` |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_384`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-manifest` | Task-specific source/selection identity file |
| `--source-cache` | Prepared input, model or cache location required by this implementation |
| `--output-dir` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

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

Reference paths declared by this source: `reference/annotation_layout.png`, `reference/annotation_layout.png`.

Media constants declared by this source: `FPS: 20`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes reference is deterministic answer free layout; prompt limits reference to style and keeps answer inference. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
