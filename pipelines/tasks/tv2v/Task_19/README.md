# OOPS! reverse video

**“Reconstruct the immediately preceding event from video showing its aftermath.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_19` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Inverse Processes & Order Reconstruction (`Q1`) |
| Observed scene domains | Transportation and mobility (`TRN`); Human activities and interaction (`HUM`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-19) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | Oops! — Unintentional Action Dataset |
| Pipeline version | `3.5.0` |
| Final data inventory | 6 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Reconstruct the immediately preceding event from video showing its aftermath.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_19
```

## Task definition

Generate the causal lead-in to the same incident rather than reversing frame order. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Infer and generate the immediately preceding video segment that caused the situation shown in an accident's aftermath.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Oops! adapter reads explicit transition manifests and preserves source annotation values and boundaries. Reviewed event windows take precedence; otherwise hard cuts and separated annotation clusters define single-event partitions, and unannotated partitions are never emitted.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/oops.py](src/pipeline/oops.py) | Convert Oops! transition annotations into reverse-causality V2V samples. — `PipelineError`, `VideoInfo`, `TransitionRecord`, `EventPlan` |
| [scripts/generate.py](scripts/generate.py) | Generate isolated Task_19 events as after-to-before V2V samples. — `non_negative`, `positive`, `scene_cut_threshold`, `build_parser` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_19`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | extracted Oops! source tree containing video files |
| `--manifest` (required) | annotation manifest (JSON/JSONL/CSV/TSV); event_id plus event start/end may optionally provide a reviewed single-event override |
| `--output-root` | new versioned parent directory for Task_19_oops_reverse_video samples |
| `--output-fps` | constant output FPS for encoded samples |
| `--limit` | max manifest records to consider; useful for smoke tests |

Supply the extracted Oops! video tree and one or more JSON, JSONL, CSV or TSV annotation manifests. The loader accepts its documented common layouts and records effective event boundaries instead of assuming an unpublished archive structure.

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
