# Doodle stroke order reconstruction

**“Complete a skipped-step doodle into a continuous stroke-by-stroke drawing animation.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_238` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Temporal Gaps & Object Completion (`R3`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-238) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `0.5.0-start-cued-fine-step-v2v-interpolation` |
| Final data inventory | 1,200 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Transform the start-point-guided, jump-step doodle progression into a smooth, frame-complete drawing animation. Begin at the indicated location and reconstruct the missing in-between motion while preserving the visible stroke order, every pen-up boundary, the relative drawing speed, and the final geometry.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_238
```

## Task definition

Follow the guided starting state and the source stroke order. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Complete the skipped stages of a start-point-guided doodle into a coherent stroke-by-stroke drawing animation.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Quick, Draw! loader validates vector drawings and deterministic manifests. Selection covers rendering risks; vector-to-video rendering builds the partial input and continuous target with paired-frame validation.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task_238 deterministic source-to-four-file pipeline. — `Task238Pipeline`, `generate_one`, `run` |
| [src/pipeline/source.py](src/pipeline/source.py) | Quick, Draw! source validation and deterministic manifest selection. — `category_url`, `validate_drawing`, `selection_score`, `build_manifest` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic Quick, Draw! vector-to-video rendering. — `render_pair`, `validate_pair` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_238 configuration. |
| [src/pipeline/selection.py](src/pipeline/selection.py) | Deterministic risk-stratified sample candidate selection. — `record_facts`, `select_validation_records`, `choose` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_238`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-ids` | Prepared input, model or cache location required by this implementation |
| `--selection` | Task-specific source/selection identity file |
| `--manifest` | Task-specific source/selection identity file |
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

Media constants declared by this source: `FPS: 12`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
