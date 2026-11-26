# Category instance counting

**“Count distinct instances of a requested category across a video and mark first appearances.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_181` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Transportation and mobility (`TRN`); Human activities and interaction (`HUM`); Nature and Earth observation (`ENV`); Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-181) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | YouTube-VIS 2021 |
| Pipeline version | `0.2.0` |
| Final data inventory | 3,906 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Count the "{category}" instances that appear in the video. In every frame, show a counter in the top-left corner displaying how many distinct {category} instances have appeared so far. When a new instance appears for the first time, increase the counter by one and briefly highlight that instance with a red outline. Do not count the same instance twice if it leaves and comes back, and keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_181
```

## Task definition

Avoid counting the same tracked instance twice; keep counters and highlights aligned to first-appearance events. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Count distinct instances of the specified class cumulatively across frames without duplication, marking their first appearances in the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The YouTube-VIS 2021 adapter loads category, instance and frame annotations. Candidate facts determine first-appearance events, and the renderer adds counters and outlines to the source video using deterministic layout rules.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task 181 deterministic candidate selection, rendering, and validation. — `CandidateFacts`, `FocusSlot`, `HighlightEvent`, `Task181Pipeline` |
| [src/pipeline/source.py](src/pipeline/source.py) | Strict YouTube-VIS 2021 train annotation and frame access. — `CategoryRecord`, `VideoRecord`, `InstanceRecord`, `Candidate` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic counter/outline rendering and lossless H.264 encoding. — `CounterLayout`, `counter_plate_mask`, `draw_counter`, `outline_band` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [scripts/generate.py](scripts/generate.py) | Generate deterministic Task 181 YouTube-VIS category-counting samples. — `positive_int`, `non_negative_indices` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_181`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--annotations` (required) | Official YouTube-VIS 2021 train instances.json |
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
