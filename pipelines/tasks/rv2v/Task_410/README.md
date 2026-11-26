# Yeast budding state visualization

**“Classify budding states over a three-focus-plane yeast-cell video using six state references.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_410` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-410) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | DetecDiv |
| Pipeline version | `1.2.0` |
| Final data inventory | 5,000 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Analyze the tracked yeast mother cell across all three synchronized focal planes and use the reference examples to recognize its official state and state transitions over time. For each frame, visualize the corresponding official label as unbudded, small bud, large bud, dead, empty, or clog, while preserving the microscopy views.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_410
```

## Task definition

Track the mother cell's state and transitions while preserving the observed cellular sequence. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the six reference state classes to classify a yeast mother cell frame by frame across three focal planes and visualize state transitions.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A frozen DetecDiv manifest binds source sequences and selection. The renderer builds the input canvas, state-reference display and target-state visualization, then audits the decoded input/target relationship.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `sha256`, `load_selection`, `verify_frozen_manifest`, `Task410Pipeline` |
| [src/pipeline/render.py](src/pipeline/render.py) | `input_canvas`, `target_canvas`, `render_reference`, `render_pair` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | `sha256`, `tree_sha256` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_410`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.lock.txt](requirements.lock.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--frozen-manifest` (required) | Task-specific source/selection identity file |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output` (required) | Destination for samples or a generation record |
| `--selection` | Task-specific source/selection identity file |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-ids` | Prepared input, model or cache location required by this implementation |
| `--exact-source-archive` | Prepared input, model or cache location required by this implementation |
| `--exact-source-archive-sha256` | Prepared input, model or cache location required by this implementation |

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

Reference paths declared by this source: `reference/official_state_exemplars.png`, `reference/official_state_exemplars.png`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes selection is coverage backed and group safe; ids and prompt. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
