# Near field obstacle warning

**“Highlight surfaces that will soon enter a near-field region using distance-coded warnings.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_102` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Future Trajectories & Interaction Anticipation (`D4`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-102) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | TUM RGB-D Dataset and Benchmark |
| Final data inventory | 32 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Highlight surfaces that will soon enter a near-field region using distance-coded warnings.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_102
```

## Task definition

Align warnings with the current view and the task's future occupancy horizon. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Predict surface regions about to enter close range and warn of them in the current view using a distance color scale.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The TUM RGB-D adapter synchronizes RGB, depth and camera poses. It projects future near-field occupancy into the current view and renders the task's distance-coded warning target.

| Implementation | What to inspect |
| --- | --- |
| [core/sample.py](core/sample.py) | Task-agnostic four-file media, local-write, and S3-publish helpers. — `TaskSample`, `inspect_video`, `validate_sample`, `write_sample` |
| [src/pipeline/generate.py](src/pipeline/generate.py) | Deterministic TUM RGB-D future near-field occupancy pipeline. — `TimedPath`, `Pose`, `FramePoint`, `Candidate` |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_102`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [src/pipeline/generate.py](src/pipeline/generate.py); from the exported task directory, inspect its options with:

```bash
PYTHONPATH=. python src/pipeline/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-cache` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Generate the first N deterministic candidates, including valid skips. |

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
