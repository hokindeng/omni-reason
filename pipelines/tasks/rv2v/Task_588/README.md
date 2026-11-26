# Reference anchored world surface decal propagation

**“Keep a referenced yellow arrow anchored to the same ground surface as the camera moves.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_588` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-588) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 4,149 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/render.py](src/render.py):

> Keep the yellow arrow shown in the reference image attached to the same ground surface throughout the input video. Preserve its physical position, size and orientation while following the changing camera perspective. Hide portions occluded by foreground surfaces, and let the arrow leave the image when it moves out of view. Preserve the original scene, frame order and timing.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_588
```

## Task definition

Preserve the decal's world position, size and orientation; apply perspective and foreground occlusion correctly. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Anchor the reference image's yellow arrow at the same ground location throughout the video, with projection and visibility changing correctly as the camera moves.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A version-pinned reader retrieves bounded source archive members. The renderer projects the first-frame surface decal through the scene geometry, clips near-plane crossings and uses depth to hide occluded portions.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Seekable exact-VersionId S3 reader for bounded ZIP members. — `VersionedObject`, `seek`, `tell`, `read` |
| [src/render.py](src/render.py) | Depth-tested propagation of a first-frame world-surface decal. — `clip_near`, `render` |
| [scripts/generate.py](scripts/generate.py) | Create bounded, source-bound RV2V engineering samples without Raw copies. — `cmd`, `encode`, `members`, `build` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_588`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--source-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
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

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_catalog.py](tests/test_catalog.py), [tests/test_render.py](tests/test_render.py). Their scope includes scope selection and first n; tamper fails before reading raw; only visible surface changes; foreground hides decal. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
