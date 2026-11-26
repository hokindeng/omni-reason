# Reference guided camera motion transfer

**“Transfer the reference video's camera motion to the input scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_563` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Novel-view & Camera-path Synthesis (`V1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-563) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Final data inventory | 1,154,791 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/source.py](src/source.py):

> Recreate the scene and action in the input video using the camera movement shown in the reference video. Preserve the input scene, subjects, appearance, and action timing; change only the camera viewpoint and motion. For regions newly revealed by the camera motion that are not visible in the input video, infer and complete plausible content consistent with the observed scene, geometry, appearance, and temporal continuity. Do not transfer the reference scene or its subjects.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_563
```

## Task definition

Preserve the input's content and action while following the requested changing viewpoint. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Transfer the reference video's camera motion to the input scene, producing new-view video that preserves content and actions.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

CameraClone source-native pairings and an index define the input/reference/target triplets. Exact-version streamed archive extraction checks compressed parts; generation preserves native media bytes and verifies deterministic replay.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline.py](src/pipeline.py) | Byte-preserving native RV2V generation with deterministic, checked replay. — `probe`, `load_cache`, `generate` |
| [src/source.py](src/source.py) | Source-native CameraClone pairing; all processing is performed on the EC2 worker. — `canonical`, `inventory`, `path_info`, `pairing` |
| [src/archive.py](src/archive.py) | Version-pinned streamed archive extraction, with complete compressed-part SHA checks. — `Parts`, `extract`, `readable`, `readinto` |
| [scripts/generate.py](scripts/generate.py) | EC2 CLI: deterministic list, bounded generate, and explicit full archive extraction. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_563`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--csv` (required) | See the argument declaration for its exact accepted value |
| `--index` (required) | See the argument declaration for its exact accepted value |
| `--limit` | Bounded selection; source preflight may still inspect more inputs |
| `--cache-manifest` | Task-specific source/selection identity file |
| `--output-root` | Destination for samples or a generation record |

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

Included checks: [tests/__init__.py](tests/__init__.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes reject wrong trajectory; reject content change. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
