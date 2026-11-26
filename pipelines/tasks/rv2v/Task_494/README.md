# Robot multiview reproduction

**“Reproduce a robot interaction from the fixed camera view shown in a reference image.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_494` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Cross-Camera & Projection Conversion (`V2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-494) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 1,567,038 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline.py](src/pipeline.py):

> Reproduce the complete robot interaction in the input video from the fixed camera viewpoint shown in the reference image. Preserve the identities of the robot and objects, the action progression, and the temporal order. Keep the reference viewpoint fixed throughout the output video.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_494
```

## Task definition

Preserve the complete robot trajectory and scene while changing to the referenced camera. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reproduce robot-interaction video from the fixed camera viewpoint shown in the reference image.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The RoboNet adapter enumerates complete-trajectory camera pairs from a fixed inventory. It decodes the corresponding sources, extracts reference conditioning and creates deterministic paired-view samples.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | RoboNet complete-trajectory, reference-conditioned camera transfer. — `digest`, `load_inventory`, `candidates`, `decode_source` |
| [src/export_inventory.py](src/export_inventory.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_494`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--inventory` (required) | Task-specific source/selection identity file |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output` (required) | Destination for samples or a generation record |
| `--limit` | Bounded selection; source preflight may still inspect more inputs |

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

Media constants declared by this source: `FPS: 6`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes pairs first n and global identity; full trajectory reference rgb and strict resume. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
