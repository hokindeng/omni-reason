# Video instance identity tracking

**“Render instance segmentation on a black background with stable colors.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_144` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Transportation and mobility (`TRN`); Built and spatial environments (`BUI`); Human activities and interaction (`HUM`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-144) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.0.3` |
| Final data inventory | 3,149 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Render a frame-aligned instance mask video on a black background. Give every annotated object instance a distinct color and keep that instance's color unchanged for the complete video.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_144
```

## Task definition

Keep each instance's color and identity consistent across the aligned video. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert video into frame-aligned segmentation masks on a black background, using fixed colors to distinguish instances.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VIPSeg adapter selects candidates and reads publisher masks. A fixed palette renders each instance on the target canvas, and the pipeline encodes the paired source and mask videos.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task_144 deterministic candidate selection and sample generation. — `Task144Pipeline`, `download_raw`, `candidates`, `generate_one` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic VIPSeg mask rendering and H.264 encoding. — `numeric_stem`, `fixed_palette`, `render_masks`, `encode` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_144 parameters. |
| [scripts/generate.py](scripts/generate.py) | Standard Task_144 generation entry point. — `resolve_clean_commit` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_144`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-ids` | Generate named deterministic candidates for representative validation evidence. |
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
```

Media constants declared by this source: `FPS: 5`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
