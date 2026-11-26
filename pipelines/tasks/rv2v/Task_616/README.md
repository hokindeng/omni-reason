# Echocardiography cardiac cycle function visualization

**“Visualize left-ventricle contours, cardiac phase and a volume-proxy trajectory on echocardiography.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_616` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Segmentation & Foreground Extraction (`P1`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-616) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | EchoNet-Synthetic-v1 Dynamic |
| Pipeline version | `1.2.0` |
| Final data inventory | 9,888 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Using the input echocardiogram and the answer-free Reference video, whose panel shows only generic field categories such as PHASE, FRAME, FUNCTION, and EVENT, create a synchronized cardiac-cycle visualization. Preserve the source anatomy, frame count, geometry, and timing; fill the Target panel with the current systolic or diastolic phase, frame position, exact paired ejection fraction, ED/ES event state, and normalized left-ventricular volume-proxy trace, and outline the left ventricle.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_616
```

## Task definition

Align all overlays to the source frames and use the task's reference semantics to interpret the cycle. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay a left-ventricle contour, cardiac-cycle state and volume-proxy trajectory synchronized with the echocardiography frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A fixed EchoNet-Dynamic segmentation model produces per-frame LV masks. Cardiac analysis derives cycle states and volume proxies; deterministic media encoding and metadata bind the visualization to source clips and weight identities.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Atomic, resumable Task 616 sample generation. — `load_source_report`, `generate_sample` |
| [src/pipeline/source.py](src/pipeline/source.py) | Exact source discovery, candidate ordering, and video probing. — `Candidate`, `VideoProbe`, `canonical_json_sha256`, `interpret_publisher_geometry` |
| [src/pipeline/media.py](src/pipeline/media.py) | Deterministic H.264 writing and exact media inspection. — `MediaInfo`, `write_video`, `inspect_video`, `assert_video` |
| [src/pipeline/render.py](src/pipeline/render.py) | Render same-size answer-free Reference and precise synchronized Target videos. — `coarse_ef_label`, `build_input_frames`, `build_reference_frames`, `build_target_frames` |
| [src/pipeline/cardiac.py](src/pipeline/cardiac.py) | Deterministic cycle analysis from per-frame LV masks. — `CardiacAnalysis`, `analyze_masks` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_616`. Its original location settings are `__OMNI_RV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--source-report` (required) | Destination for samples or a generation record |
| `--feasibility-census` (required) | Task-specific source/selection identity file |
| `--weights` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--selection` | Task-specific source/selection identity file |

Generation requires the exact segmentation weights, source report and feasibility census as well as video data. The contour/cycle target is a task construction based on that fixed model, not a new clinical diagnosis.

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

Reference paths declared by this source: `reference/reference_video.mp4`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes published geometry discrepancy is narrowly interpreted; all rendered roles have one geometry and reference has no labels. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
