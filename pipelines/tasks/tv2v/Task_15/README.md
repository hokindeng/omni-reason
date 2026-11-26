# Background replacement

**“Replace a green-screen background with a scene-compatible environment.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_15` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Sports and exercise (`SPT`); Nature and Earth observation (`ENV`); Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-15) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `1.0.1` |
| Final data inventory | 89 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Replace the solid chroma-key green background with {description}. Preserve every foreground subject exactly—appearance, silhouette, position, scale, motion, and timing—and change only the green-background region. Produce a temporally coherent natural video with no remaining chroma-key green.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_15
```

## Task definition

Preserve foreground appearance, boundaries and motion across the video. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Replace the video's green screen with a scene-compatible, temporally coherent real environment while preserving foreground appearance and motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The DAVIS-based adapter discovers foreground/mask sequences and assembles deterministic background-replacement pairs. A retained legacy compositing branch documents an earlier production route; the task pipeline validates current paired output identities.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic DAVIS-to-V2V pipeline for Task 15. — `Candidate`, `discover_candidates`, `validate_sample`, `TaskPipeline` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/legacy_compose_b.py](src/pipeline/legacy_compose_b.py) | `seq_of`, `even`, `rw`, `mp4` |
| [scripts/generate.py](scripts/generate.py) | `nonnegative_int`, `positive_int` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_15`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-archive` | Prepared input, model or cache location required by this implementation |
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
```

Media constants declared by this source: `FPS: 12`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
