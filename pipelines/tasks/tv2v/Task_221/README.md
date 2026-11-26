# Rigid body 3d velocity visualization

**“Visualize rigid objects' translational and rotational motion with stable identities.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_221` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-221) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `1.4.0` |
| Final data inventory | 58,803 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Visualize rigid objects' translational and rotational motion with stable identities.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_221
```

## Task definition

Show motion directions and relative speeds for the same identifiable bodies throughout the clip. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay stable identities, translation and rotation directions, and relative speed information for the main recognizable rigid objects.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Official Kubric MOVi records provide object states and source frames. The pipeline resolves projection conventions, binds source inventories and renders velocity/rotation overlays from those recorded states.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Build deterministic velocity-overlay targets from official Kubric MOVi records. — `load_font`, `SourceRef`, `ProjectionConvention`, `source_inventory` |
| [src/pipeline/config.py](src/pipeline/config.py) | `canonical_ordinal_from_source` |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_221`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--data-dir` (required) | See the argument declaration for its exact accepted value |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--raw-inventory` (required) | Task-specific source/selection identity file |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--candidate-inventory-json` | Task-specific source/selection identity file |
| `--skip-raw-validation` | See the argument declaration for its exact accepted value |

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

Media constants declared by this source: `FRAME_COUNT: 24`, `FPS: 12`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes inventory is complete and zero based; first round covers every variant. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
