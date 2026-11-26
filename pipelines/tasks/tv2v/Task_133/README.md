# Video saliency gaze prediction

**“Overlay a translucent visual-attention heatmap on video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_133` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Attention & Gaze Estimation (`P4`) |
| Observed scene domains | Arts and animation content (`ART`); Human activities and interaction (`HUM`); Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-133) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `1.0.0` |
| Final data inventory | 7,540 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Predict where human visual attention focuses in this video and render the predicted attention as a semi-transparent heat map overlaid on the original frames, keeping all original content visible.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_133
```

## Task definition

Represent the source's viewer fixation distribution while preserving the underlying frame and timing. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict viewers' visual attention and overlay its distribution as a semitransparent heatmap on the original frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A gaze-store adapter loads timestamped fixation records. Letterboxing and heatmap rendering align the attention distribution to source frames; generation checks source identities and paired output media.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `GenerationResult`, `TaskPipeline`, `to_json`, `close` |
| [src/pipeline/source.py](src/pipeline/source.py) | `Candidate`, `discover_dhf1k`, `discover_hollywood2`, `discover_candidates` |
| [src/pipeline/render.py](src/pipeline/render.py) | `Letterbox`, `round_half_up`, `letterbox_for`, `render_pair` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [src/pipeline/gaze.py](src/pipeline/gaze.py) | `GazeRecord`, `FixationBatch`, `HollywoodGazeStore`, `load_fixations` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_133`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--dhf1k-inventory` | Task-specific source/selection identity file |
| `--hollywood2-avi-inventory` | Task-specific source/selection identity file |
| `--source-filter` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--audit-output` | Destination for samples or a generation record |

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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes frozen prompt and candidate counts; frozen audit identities. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
