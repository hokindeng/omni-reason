# Language grounded target tracking

**“Track the object described by the instruction and draw a tight red box when visible.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_150` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Transportation and mobility (`TRN`); Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-150) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | LaSOT-CVPR2019 |
| Pipeline version | `0.3.0` |
| Final data inventory | 36,891 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Track the target described as "{description}" throughout the video. In every frame where it is visible, draw a tight red bounding box around it. Do not draw the box when the target is fully occluded or out of view. Keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_150
```

## Task definition

Keep the same referred object's identity through motion and occlusion. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continuously track the single target referred to by the text and overlay a tight red bounding box whenever it is visible.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The LaSOT adapter reads language descriptions, sequences and bounding-box annotations through bounded archive access. Candidate exclusions and visibility determine where the target box is drawn; generation preserves aligned source frames.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `Exclusion`, `Candidate`, `TaskPipeline`, `as_dict` |
| [src/pipeline/source.py](src/pipeline/source.py) | `S3RangeReader`, `BoundingBox`, `SequenceLocation`, `SequenceAnnotations` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [scripts/generate.py](scripts/generate.py) | `positive_int`, `non_negative_indices` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_150`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--raw-s3-prefix` | See the argument declaration for its exact accepted value |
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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
