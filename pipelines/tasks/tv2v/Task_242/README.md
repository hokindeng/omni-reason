# Radar precipitation nowcasting

**“Forecast the next hour of radar echo motion, shape and intensity from historical VIL observations.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_242` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Natural & System-State Forecasting (`D3`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-242) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | SEVIR VIL |
| Pipeline version | `0.1.1` |
| Final data inventory | 55,882 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> The Input video shows 13 consecutive weather-radar maps of Vertically Integrated Liquid (VIL) over one fixed region, sampled every five minutes. VIL summarizes the radar-estimated amount of liquid water through the atmospheric column; the categorical colors represent increasing encoded VIL intensity. This is precipitation nowcasting: infer how the same storm cells move and evolve from the observed sequence, including changes in position, shape, growth, decay, splitting, and merging. Generate the next 12 VIL radar frames for the same grid and color scale, covering the following 60 minutes at five-minute intervals.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_242
```

## Task definition

Preserve the radar coordinate system and fixed intensity palette across the prediction interval. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict the next hour of radar-echo motion, shape and intensity evolution from the historical VIL sequence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SEVIR adapter cleans the catalog and assigns event-level splits. A frame-audited manifest selects historical/future windows; deterministic VIL colorization and encoding construct the corresponding videos.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Generate Task 242 samples from a frame-audited manifest. — `sample_id`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | SEVIR catalog cleaning, event-level splitting, and VIL access. — `split_for`, `catalog_candidates`, `open_vil`, `read_event` |
| [core/sample.py](core/sample.py) | Task-agnostic four-file media and atomic local-write helpers. — `probe_video`, `TaskSample`, `validate_sample`, `write_sample` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic SEVIR VIL palette and H.264 encoding. — `colorize`, `encode` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 242 constants. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_242`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--output` (required) | Destination for samples or a generation record |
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

Media constants declared by this source: `WIDTH: 384`, `HEIGHT: 384`, `FPS: 2`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
