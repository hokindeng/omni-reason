# Wetland bird species localization visualization

**“Identify and localize bird species from the supplied field guide in wetland video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_527` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Grounding, Matching & Relations (`P2`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-527) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 1,395 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Identify and localize bird species from the supplied field guide in wetland video.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_527
```

## Task definition

Mark each in-guide bird with the correct species identity while preserving the source footage. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the shared bird guide to identify and individually locate guide-listed species in wetland video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The renderer consumes an exact sample manifest, official annotations, source videos and shared field-guide reference. It produces paired unannotated/annotated clips using those source-grounded locations and identities.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/renderer.py](src/pipeline/renderer.py) | Render one exact Input/Target pair from official annotations. — `render_sample` |
| [scripts/generate.py](scripts/generate.py) | Deterministic bounded generator for Task 527 Validation samples. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_527`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--annotations` (required) | See the argument declaration for its exact accepted value |
| `--videos` (required) | See the argument declaration for its exact accepted value |
| `--reference` (required) | See the argument declaration for its exact accepted value |
| `--output` (required) | Destination for samples or a generation record |
| `--commit` (required) | Actual producing checkout identity |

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

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes renderer and metadata contract. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
