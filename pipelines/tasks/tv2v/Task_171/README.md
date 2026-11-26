# Human skeleton annotation

**“Overlay human joints and skeleton links on the original video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_171` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Joints & Skeletal Structure (`G2`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-171) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | AIST++ / AIST Dance Video Database |
| Pipeline version | `1.0.0` |
| Final data inventory | 77,495 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Annotate the 2D human body skeleton throughout the video. In every frame, draw the available COCO keypoints as dots and connect them with bones, using blue for the left-side limbs, green for the right-side limbs, and yellow for the torso and head. Do not draw a keypoint when its 2D annotation is missing, invalid, low-confidence, or outside the frame, and do not draw any bone connected to an omitted keypoint. Keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_171
```

## Task definition

Track motion while distinguishing left/right limbs and torso under the declared visibility rules. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay joint markers and skeletal connections that follow human motion, distinguishing the left limbs, right limbs and torso.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The AIST++ adapter reads pinned 2D-keypoint archive members. Exact 60-frame source windows are decoded, the COCO-17 availability policy determines visible joints/links, and deterministic paired encoding retains the original scene.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic AIST++ Raw-to-four-file Task_171 pipeline. — `TaskPipeline`, `result_json`, `client`, `run` |
| [src/pipeline/sources.py](src/pipeline/sources.py) | Pinned Raw artifact access and deterministic Task_171 candidate enumeration. — `Candidate`, `verify_local_artifact`, `make_s3_client`, `download_exact_artifact` |
| [src/pipeline/media.py](src/pipeline/media.py) | Exact-60 source decoding and deterministic paired H.264 encoding. — `require_ffmpeg`, `probe_video`, `decode_window`, `H264Encoder` |
| [src/pipeline/render.py](src/pipeline/render.py) | Frozen COCO-17 availability and deterministic rasterization rules. — `FrameRenderStats`, `WindowRenderStats`, `classify_availability`, `render_frame` |
| [src/pipeline/annotations.py](src/pipeline/annotations.py) | Read pinned AIST++ keypoints2d members without extracting the archive. — `AnnotationStore`, `close`, `window` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_171`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` | Destination for samples or a generation record |
| `--cache-root` | Prepared input, model or cache location required by this implementation |
| `--num-samples` | Process the first N canonical candidates, including valid resumed samples |
| `--selection-file` | Process a frozen task171-gate-b-selection/1 representative set |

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

Media constants declared by this source: `WIDTH: 1920`, `HEIGHT: 1080`, `FPS: 60`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
