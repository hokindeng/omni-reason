# Reference initialized soccer team position minimap reconstruction

**“Reconstruct a soccer match as a fixed overhead player-position minimap using a first-frame reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_469` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-469) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 13,211 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Reconstruct a soccer match as a fixed overhead player-position minimap using a first-frame reference.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_469
```

## Task definition

Maintain the reference's pitch coordinates and team assignments as the players move. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the first-frame reference to map people in soccer video onto a fixed-coordinate overhead minimap with consistent team identities.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SoccerNet adapter reads source labels and candidate windows. Rendering converts pitch coordinates to a fixed minimap and builds a frame-zero-only reference, excluding future player positions from conditioning.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Minimal deterministic SoccerNet source adapter for Task469. — `load_labels`, `rows_for_image`, `window` |
| [src/reference.py](src/reference.py) | Task469 Reference semantics: frame zero only, never future positions. — `reference_spec` |
| [src/render.py](src/render.py) | Task469 visible target and frame-0 Reference renderer. — `pitch_xy`, `target_frame`, `reference_frame` |
| [scripts/generate.py](scripts/generate.py) | Deterministic Task469 producer for bounded Gate-A/Validation runs. — `encode`, `candidates`, `make_meta`, `run` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_469`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
PYTHONPATH=. python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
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

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_contract.py](tests/test_contract.py), [tests/test_source_render.py](tests/test_source_render.py). Their scope includes task bound id; reference is frame zero only; pitch bounds and colors; rows ignore unlabeled. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
