# Video harmonization

**“Harmonize a composited foreground with its original video background.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_105` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Photometric & Color Correction (`R4`) |
| Observed scene domains | Human activities and interaction (`HUM`); Sports and exercise (`SPT`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-105) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `0.1.0` |
| Final data inventory | 3,194 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Harmonize the foreground color and illumination with the background while preserving the scene content and motion.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_105
```

## Task definition

Correct color and illumination while preserving the scene content and motion. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Harmonize the foreground's color and lighting with the original background while preserving scene content and motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The HYouTube adapter discovers aligned composite/harmonious source pairs, checks the archive inventory and media contract, then assembles the paired clips and task metadata.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Generate aligned composite-to-harmonious HYouTube video pairs. — `Candidate`, `inventory`, `validate_task_sample`, `generate` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_105`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-zip` (required) | See the argument declaration for its exact accepted value |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--inventory-json` | Task-specific source/selection identity file |
| `--skip-raw-sha` | See the argument declaration for its exact accepted value |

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

Media constants declared by this source: `FRAME_COUNT: 20`, `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
