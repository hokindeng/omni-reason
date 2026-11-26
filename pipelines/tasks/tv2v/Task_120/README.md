# Dense optical flow visualization

**“Visualize forward dense optical flow between consecutive video frames.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_120` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Motion Estimation & Temporal Correspondence (`M2`) |
| Observed scene domains | Human activities and interaction (`HUM`); Nature and Earth observation (`ENV`); Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-120) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | MPI Sintel Optical Flow |
| Pipeline version | `1.8.0-sintel-clarity` |
| Final data inventory | 46 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Visualize the forward optical flow between each pair of consecutive video frames. Use red for leftward motion, cyan for rightward motion, purple for downward motion, and yellow-green for upward motion. Make faster motion more saturated, reaching full saturation at 40 pixels of displacement. Show still areas as white and invalid areas as black.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_120
```

## Task definition

Use a fixed direction/magnitude color mapping and maintain the source pair's frame alignment. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Estimate and visualize dense forward optical flow between each pair of adjacent video frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The MPI Sintel adapter discovers aligned RGB, forward-flow and validity assets. The flow loader decodes source fields and masks, renders the fixed HSV mapping, and verifies the encoded visualization against the source.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | End-to-end Task 120 Stage 1 pipeline. — `PipelineConfig`, `TaskPipeline`, `validate`, `run` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Discover aligned MPI Sintel RGB and forward-flow assets. — `SequenceSource`, `discover_sequences`, `stable_key` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/flow.py](src/pipeline/flow.py) | Read source flow fields and render the fixed Task 120 HSV visualization. — `read_flo`, `decode_mask`, `render_flow_hsv` |
| [src/pipeline/video.py](src/pipeline/video.py) | Encode aligned RGB and dense-flow visualization videos. — `validate_flow_round_trip`, `decode_rgb`, `write_video` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_120`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dataset-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Generate/validate the first N candidates |
| `--source-filter` | Substring matched against render-pass/sequence |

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

Media constants declared by this source: `FPS: 24`, `WIDTH: 1024`, `HEIGHT: 436`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_flow_legibility.py](tests/test_flow_legibility.py), [tests/test_sintel_source.py](tests/test_sintel_source.py), [tests/test_video_boundary_halo.py](tests/test_video_boundary_halo.py). Their scope includes square root mapping reduces background saturation; two pixel pooling preserves adjacent direction detail; discovers clean and final with n to n minus one contract; rejects missing invalid mask. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
