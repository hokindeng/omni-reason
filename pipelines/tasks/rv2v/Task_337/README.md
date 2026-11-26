# Robot demonstration completion quality visualization

**“Assess a complete robot demonstration using the supplied completion-quality rubric.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_337` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Correctness & Quality Assessment (`Q4`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-337) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | RH20T |
| Pipeline version | `1.3.0` |
| Final data inventory | 5,113 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Evaluate the ENTIRE robot demonstration for this task:
> "{task_description}"
>
> Use the supplied completion-quality rubric Reference as the authoritative decision guide, including
> its final-state, whole-episode, material-defect, and tie-break rules. Preserve every original frame,
> frame order, timing, camera view, robot motion, object, and background. Add only the fixed panel with
> the chosen status and, for a completed task, one quality score and matching highlighted tick. Use
> large, clear text.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_337
```

## Task definition

Preserve the entire demonstration and add a fixed status/quality panel following the rubric's final-state and tie-breaking rules. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Assess the full robot demonstration using the reference scale and overlay a fixed conclusion panel without changing the demonstration.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The RH20T adapter binds video, metadata and timestamps. It rejects frozen sources, renders an answer-free rubric reference, adds a deterministic result panel and audits the unchanged video outside that panel.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task 337 deterministic RH20T completion-quality pipeline. — `read_timestamps`, `require_non_frozen_video`, `Task337Pipeline`, `validate_existing` |
| [src/pipeline/source.py](src/pipeline/source.py) | Version-bound RH20T source inventory and materialization. — `load_inventory`, `materialize_candidate`, `inventory_sha256` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic Task 337 status-panel rendering. — `overlay_bbox`, `build_overlay`, `render_pair`, `audit_overlay_pair` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 337 RV2V configuration. — `status_for_rating` |
| [src/pipeline/reference_card.py](src/pipeline/reference_card.py) | Deterministically render the answer-free Task 337 scoring rubric Reference. — `render_reference_card` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_337`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-ids` | Prepared input, model or cache location required by this implementation |
| `--inventory` | Task-specific source/selection identity file |
| `--source-root` | Prepared input, model or cache location required by this implementation |
| `--output` | Destination for samples or a generation record |
| `--download-raw` | See the argument declaration for its exact accepted value |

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

Reference path declared by this source: `reference/rating_rubric.png`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes full inventory requires bound passing privacy and qc; rating mapping. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
