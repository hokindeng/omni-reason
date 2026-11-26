# Medical segmentation

**“Highlight the requested anatomy or lesions in medical-image video using class-specific colors.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_1` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Segmentation & Foreground Extraction (`P1`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-1) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `0.5.1-dev` |
| Final data inventory | 36,053 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Highlight the requested anatomy or lesions in medical-image video using class-specific colors.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_1
```

## Task definition

Keep the segmentation aligned to each source frame or slice and preserve the declared class-to-color mapping. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Locate the specified anatomical structures or lesions in medical video and highlight them frame by frame with class-specific colors.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The unified medical pipeline cross-checks source/profile registries, loads labeled volumes or frame sequences and builds deterministic windows. Profile-specific rendering produces the paired image and segmentation videos in one candidate stream.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Unified Task_1 medical-segmentation pipeline. — `window_bounds`, `label_value_counts`, `load_volume`, `render_slice` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [src/pipeline/global_stream.py](src/pipeline/global_stream.py) | Validation helpers for the unified cross-profile candidate stream. — `file_sha256`, `ordered_profile_ids`, `validate_candidate_manifest` |
| [src/pipeline/identity.py](src/pipeline/identity.py) | Stable identity helpers for the unified Task_1 candidate stream. — `format_sample_id` |
| [src/pipeline/registry.py](src/pipeline/registry.py) | Load and cross-check the frozen Task_1 source/profile registries. — `RegistryBundle`, `load_registries` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_1`. Its original location settings are `__OMNI_TV2V_BUCKET__` and `__OMNI_LEGACY_DATA_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Prepared input, model or cache location required by this implementation |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Process only the first N deterministic samples |
| `--source-registry` | Prepared input, model or cache location required by this implementation |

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

Media constants declared by this source: `FPS: 10`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_identity_registry.py](tests/test_identity_registry.py). Their scope includes zero is first id; nine digit upper bound. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
