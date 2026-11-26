# Vision to tactile video prediction

**“Convert visual contact interactions into synchronized GelSight tactile video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_222` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-222) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `2.1.0` |
| Final data inventory | 9,766 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Generate a GelSight tactile video that matches the input video in duration and remains synchronized throughout the interaction.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_222
```

## Task definition

Preserve the original interaction duration and align tactile changes with the visual sequence. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert visual video of object-contact interactions into synchronized GelSight tactile video of the same duration.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VisGel adapter uses the complete official source release. It pairs RGB and tactile streams, checks their relationship and renders aligned videos under the fixed source and task contract.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Build aligned RGB-to-GelSight videos from the complete official VisGel release. — `canonical_json`, `validate_task_relationship`, `generate`, `resolve` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 222 full-source and rendering contract. — `prompt_for` |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_222`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-dir` | Destination for samples or a generation record |
| `--raw-seen-archive` | Prepared input, model or cache location required by this implementation |
| `--raw-unseen-archive` | Prepared input, model or cache location required by this implementation |
| `--source-census` | Task-specific source/selection identity file |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--inventory-json` | Task-specific source/selection identity file |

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

Media constants declared by this source: `FPS: 20`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes plain encoder is deterministic and adds no overlay; response strength rejects static target. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
