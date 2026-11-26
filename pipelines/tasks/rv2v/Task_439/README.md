# Reference guided liquid pouring overflow status visualization

**“Estimate container filling and overflow status throughout a pouring video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_439` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Events, Stages & Temporal Localization (`P3`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-439) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | USF RPAL Daily Interactive Manipulation - Pouring Data |
| Pipeline version | `1.1.0` |
| Final data inventory | 594 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Use the supplied Reference video only as a fixed visual legend for the panel layout, colors, and ordered labels. Its panel always shows all four categories and never indicates or changes an active status; it does not provide the answer or a capacity progression. Transform the Input water-pouring video into a frame-aligned overflow-status visualization while preserving every Input frame, timing, camera view, and scene detail. Add a compact bottom panel labeled SENSOR-ESTIMATED OVERFLOW STATUS. In the Target, at every frame, show all four ordered levels and clearly highlight exactly one active receiver-fill level: SAFE below 70% estimated capacity, WATCH from 70% to below 85%, NEAR FULL from 85% to below 100%, or OVERFLOW at or above 100%. Infer the Input's status independently from the Input; do not copy the Reference action, timing, identity, or any apparent liquid state. Do not display milliliters, numeric capacity, flow speed, tracker direction, or a motion heatmap. Treat OVERFLOW as estimated capacity exceedance rather than proof of a visibly observed spill. Keep the physical action visible: do not add blur, pixelation, black boxes, or other masking. Do not invent splashes, alter the action, remove frames, or expose audio or subject identifiers.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_439
```

## Task definition

Preserve the pouring scene and add the requested four-level status visualization at each time step. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Estimate the receiving container's fill level from pouring video and add a four-level overflow-state visualization to each frame.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The RPAL water adapter parses video and sensor time series. Container capacity and sensor-grounded filling estimates determine overflow classes; rendering produces the reference and synchronized status panels.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | End-to-end Task 439 reference-guided RV2V pipeline. — `summarize_candidates`, `select_reference_candidate`, `TaskPipeline`, `run` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Strict, privacy-safe discovery and parsing for the official RPAL water archive. — `Candidate`, `discover_candidates_with_report`, `discover_candidates`, `extract_member` |
| [core/sample.py](core/sample.py) | Atomic five-part RV2V sample writer with exact resume validation. — `probe_video`, `validate_sample`, `write_sample` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic H.264 encoding and overflow-status panel rendering. — `RenderSummary`, `render_pair`, `render_reference`, `write` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_439`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-dir` (required) | Local mirror containing water.zip |
| `--output-dir` (required) | Destination for samples or a generation record |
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
  reference/            Task-specific conditioning assets
```

Reference paths declared by this source: `reference/overflow_status_example.mp4`.

Media constants declared by this source: `FPS: 30`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_config.py](tests/test_config.py), [tests/test_metadata.py](tests/test_metadata.py), [tests/test_reference_pairing.py](tests/test_reference_pairing.py). Their scope includes mutually exclusive selection; duplicate indices fail; canonical rv2v metadata 1 0; same receiver fullest different trial. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
