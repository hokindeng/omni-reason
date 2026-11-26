# Reference guided global style transfer

**“Apply the global visual style specified by an instruction and reference image.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_7` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Style, Lighting & Weather Appearance (`E2`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`); Built and spatial environments (`BUI`); Documents, interfaces, and symbolic systems (`DIG`); Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-7) |
| Benchmark set | Transfer |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | RefVideo-6M |
| Pipeline version | `0.1.0` |
| Final data inventory | 79,337 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Apply the global visual style specified by an instruction and reference image.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task rv2v:Task_7
```

## Task definition

Preserve the video's scene and temporal content while changing its overall appearance. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Transform the whole video into the specified visual style using the text prompt and reference image.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The RefVideo-6M pipeline indexes style archive members, defines leakage-aware splits and validates frozen generation manifests. Exact-version ZIP access retrieves publisher-paired media and prompt/reference resources.

| Implementation | What to inspect |
| --- | --- |
| [src/source.py](src/source.py) | Exact-version RefVideo-6M ZIP member access for Task 7. — `validate_prompt_payload`, `assert_archive_identity`, `extract_from_s3`, `extract_from_local` |
| [core/sample.py](core/sample.py) | Construct a five-part Task 7 RV2V sample without rewriting source media. — `build_sample_metadata` |
| [src/census.py](src/census.py) | Source-inventory and ZIP-member census helpers for Task 7. — `canonical_json_bytes`, `digest`, `distribution`, `shard_index` |
| [src/config.py](src/config.py) | Frozen Task 7 source and identity constants. — `canonical_sample_id` |
| [src/manifest.py](src/manifest.py) | Frozen audit, leakage split, and generation-manifest logic for Task 7. — `load_complete_audit`, `pre_generation_exclusions`, `leakage_assignments`, `canonical_record` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_7`. Its original location settings are `__OMNI_RV2V_BUCKET__`, `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. To reproduce the frozen selection, set the TV2V bucket setting to `tv2v-data`: [eval/2026-09-03_gate-b-selection.json](eval/2026-09-03_gate-b-selection.json) records that bucket name, and the manifest check rejects any other value. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--pipeline-commit` (required) | Actual producing checkout identity |
| `--s3-source` | Prepared input, model or cache location required by this implementation |
| `--local-source` | Prepared input, model or cache location required by this implementation |
| `--local-output` | Destination for samples or a generation record |
| `--limit` | Bounded selection; source preflight may still inspect more inputs |
| `--receipt-output` | Destination for samples or a generation record |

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

Reference paths declared by this source: `reference/reference_image1.jpeg`.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_census.py](tests/test_census.py), [tests/test_media_audit.py](tests/test_media_audit.py), [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes current style archives requires complete corridor; member census and prompt contract; average hash is stable; pair alignment. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
