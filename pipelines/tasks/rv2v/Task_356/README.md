# Action genome dynamic human object relation visualization

**“Overlay dynamic human-object relations on the original video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_356` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Annotation Rendering & Spatiotemporal Alignment (`X3`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-356) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | Action Genome v1.0 / Charades |
| Pipeline version | `1.2.0` |
| Final data inventory | 9,570 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Using reference/object_tracks.json to ground every Oxx identifier to its declared object class, display color, and frame-local bounding boxes, and to ground the official person bounding boxes, produce a frame-aligned relationship visualization video. Keep the Input video unchanged. In Target, draw every current official person box in white and every current Oxx object box in its declared display color with an Oxx class label. Place a separate top panel above the video and list every current official attention, spatial, and contact tuple using the exact Oxx identifiers and Action Genome relation names. Use person:relation:Oxx for attention and contact, and Oxx:relation:person for spatial relations. Do not invent or carry boxes or relations between frames, rename labels, or omit declared boxes or tuples.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_356
```

## Task definition

Keep person/object identities and relation tuples aligned with their annotated frames. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay person and object locations and identity-matched human-object relationship tuples on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Action Genome/Charades adapter validates exact annotations, extracts their corresponding frames, tracks annotated observations and renders boxes and relation labels before sample encoding and validation.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Five-part Task_356 RV2V generation, exact resume validation, and no-overwrite. — `validate_packet`, `select_candidates`, `generate` |
| [src/pipeline/raw.py](src/pipeline/raw.py) | Exact-VersionId, SHA-verified materialization of the pinned Task_356 Raw subset. — `materialize_raw` |
| [src/pipeline/media.py](src/pipeline/media.py) | Exact annotated-frame extraction and deterministic H.264 media helpers. — `video_members`, `extract_source_video`, `extract_annotated_frames`, `encode_frames` |
| [src/pipeline/annotations.py](src/pipeline/annotations.py) | Load and validate the exact Action Genome v1.0 annotation release. — `load_candidates` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task_356 RV2V source, Reference, prompt, rendering, and media contract. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_356`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--download-raw` | See the argument declaration for its exact accepted value |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-video` | Prepared input, model or cache location required by this implementation |
| `--audit-output` | Destination for samples or a generation record |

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

Reference paths declared by this source: `reference/object_tracks.json`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_media_contract.py](tests/test_media_contract.py). Their scope includes frozen pipeline reference prompt and review fps; reference binds oxx to class and frame local bbox without relations. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
