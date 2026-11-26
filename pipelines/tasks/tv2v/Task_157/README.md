# Hand object interaction segmentation

**“Segment and track left/right hands and the objects they interact with using translucent colored overlays.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_157` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Segmentation & Foreground Extraction (`P1`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-157) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `2.0.0` |
| Final data inventory | 4,204 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Identify the hands and the object entities associated with their ongoing interactions throughout the video. In every frame, overlay a semi-transparent blue mask on the left hand, a green mask on the right hand, and a red mask on all visible regions of each object entity associated with those hand interactions. Keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_157
```

## Task definition

Keep hand identity and object-category identity consistent while following their visible masks over time. The target is supervision and evaluation material and is not supplied as an additional model input.

The source's hand-object relation labels are derived only on stable-anchor intervals. Dense masks alone are not treated as per-frame relation ground truth.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify and track the left hand, right hand and their interaction objects frame by frame, overlaying semitransparent segmentation masks by identity and class.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VISOR adapter binds dense masks to sparse relation anchors. It accepts intervals only when both hands' anchor states agree, checks persistent hand/entity adjacency and renders all visible components of the referenced semantic entity without inventing an instance ID.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic Task 157 four-file generation. — `Task157Pipeline`, `validate_task_sample`, `generate_one`, `run` |
| [src/pipeline/source.py](src/pipeline/source.py) | Frozen VISOR source inventory and deterministic candidate handling. — `SourceAsset`, `SourceRecord`, `Candidate`, `canonical_file_sha256` |
| [src/pipeline/render.py](src/pipeline/render.py) | Official-timing RGB reconstruction, mask rendering, and lossless encoding. — `nominal_fps`, `extract_window`, `render_frames`, `encode` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen source constants for Task 157. — `generation_manifest_contract` |
| [src/pipeline/contact.py](src/pipeline/contact.py) | Stable-anchor contact derivation for VISOR dense interpolations. — `SemanticEntity`, `HandState`, `IntervalAssessment`, `frame_number` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_157`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-inventory` | Task-specific source/selection identity file |
| `--candidate-manifest` | Task-specific source/selection identity file |
| `--raw-cache` | Prepared input, model or cache location required by this implementation |
| `--output` | Destination for samples or a generation record |
| `--download-raw` | See the argument declaration for its exact accepted value |
| `--s3-output-prefix` | Destination for samples or a generation record |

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
