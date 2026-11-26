# Low light video enhancement

**“Enhance low-light video with faithful brightness, color and detail recovery.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_135` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Photometric & Color Correction (`R4`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-135) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `0.4.0` |
| Final data inventory | 390 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Enhance this low-light video to normal exposure, recovering scene colors and details while suppressing noise and preserving the original scene content and motion.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_135
```

## Task definition

Reduce low-light degradation without changing scene content or movement. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Faithfully brighten low-light video, restoring color and detail while reducing noise.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SDSD/DID inventory pairs low/normal-exposure sequences and constructs consecutive windows. Exposure, alignment and overexposure measurements determine eligibility; a frozen generation catalogue supplies the publisher frames for paired encoding.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic four-file sample generation for Task 135. — `GenerationResult`, `TaskPipeline`, `to_json`, `selected` |
| [src/pipeline/generation_source.py](src/pipeline/generation_source.py) | Frozen eligible-candidate catalogue and publisher-frame reader for Task 135. — `GenerationCandidate`, `GenerationCatalogue`, `load_generation_catalogue`, `FrameWindow` |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | Fail-closed SDSD/DID pair and 60-frame window inventory. — `CandidateWindow`, `SequenceRecord`, `Inventory`, `load_official_did_splits` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 135 inventory, quality, and generation constants. — `GenerationConfig`, `validate` |
| [src/pipeline/exposure.py](src/pipeline/exposure.py) | Deterministic normal-exposure measurements and candidate evaluation for Task 135. — `normal_exposure_thresholds`, `measure_mean_luma`, `FrameExposureMeasurement`, `CandidateExposureEvaluation` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_135`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--sdsd-root` (required) | Prepared input, model or cache location required by this implementation |
| `--inventory` (required) | repeat exactly twice: one SDSD and one DID inventory |
| `--quality-dispositions` (required) | See the argument declaration for its exact accepted value |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--audit-output` | Destination for samples or a generation record |

The original CLI expects exactly one SDSD and one DID inventory plus the recorded quality dispositions. Candidate count and exposure measurements are checked before output construction.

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
