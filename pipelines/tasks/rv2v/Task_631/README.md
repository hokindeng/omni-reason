# AV2 multiview RGB and map to future 3D scene evolution

**“Predict short-horizon bird's-eye-view scene evolution from multiview driving history and a static map.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_631` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Future Trajectories & Interaction Anticipation (`D4`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-631) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Pipeline version | `0.2.0` |
| Final data inventory | 1,697 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/pipeline.py](src/pipeline/pipeline.py):

> "Predict the immediately following two seconds of scene evolution as a 10 FPS dynamic bird's-eye-view video. Input contains the preceding five seconds from all seven synchronized AV2 ring cameras. Reference provides the static t=0 BEV map in the exact Target coordinate frame: +x is upward, +y is leftward, and the white anchor is the final-Input ego pose. Preserve the Reference map exactly and predict the future cyan ego footprint plus every future actor footprint, heading, and causal in-Target trail. Do not copy dynamic objects from Reference because Reference contains none; do not infer, add, remove, or relabel map elements or actors. Target is 512 by 512 at 0.25 metres per pixel and spans approximately 96 metres forward, 32 metres backward, and 64 metres to each side. Actor colours use this exact category-to-RGB legend: " + CATEGORY_LEGEND + '.'

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_631
```

## Task definition

Keep the fixed map coordinate system while forecasting ego and traffic-participant motion. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the static map to constrain extrapolation from surround-view history into a short-term dynamic bird's-eye view of the ego vehicle and traffic participants.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Seven AV2 camera streams are composed into a history mosaic. Geometry maps the static road reference and future actor states into one BEV frame; the encoder packages synchronized history, map and future-dynamics media.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic AV2 seven-camera-history plus map Reference to future BEV. — `table_rows`, `candidate_windows`, `start_encoder`, `encode_candidate` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | Render AV2 static-map Reference and future dynamics in one fixed BEV frame. — `rotation`, `translation`, `city_to_reference`, `to_pixels` |
| [src/pipeline/mosaic.py](src/pipeline/mosaic.py) | Deterministic seven-camera AV2 mosaic at the repository's 720p ceiling. — `render_mosaic` |
| [scripts/generate.py](scripts/generate.py) | Generate Task 631 RV2V samples from the shared immutable Task 628 Raw. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_631`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--inventory` | Task-specific source/selection identity file |
| `--output` | Destination for samples or a generation record |
| `--raw-uri` | See the argument declaration for its exact accepted value |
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

Media constants declared by this source: `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes task identity and temporal contract; mosaic is seven view 1080p. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
