# Action conditioned continuation

**“Continue a video prefix according to its action instruction.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_234` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Scene & Process Continuation (`D1`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-234) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Final data inventory | 193,690 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Continue this video. The full clip shows the action: "{action_description}". Generate the continuation that naturally and physically follows from the given beginning, keeping the same scene, objects, camera and hands consistent with the input.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_234
```

## Task definition

Preserve the same scene and produce a physically coherent continuation of the observed action. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the provided opening into a physically coherent sequence in the same scene according to the action prompt.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The Something-Something V2 adapter validates official train/validation annotations. Normalized action descriptions define prompts; exact decoded-frame probing and splitting create paired prefix/continuation videos and audit their correspondence.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic four-file generation and validation for Task 234. — `select_candidates`, `validate_sample_dir`, `generate_candidate` |
| [src/pipeline/source.py](src/pipeline/source.py) | Load and validate the official SSv2 train/validation annotation inventory. — `load_candidates` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen task-wide configuration for Task 234. — `normalize_action_description`, `build_prompt`, `PipelineConfig`, `validate` |
| [src/pipeline/models.py](src/pipeline/models.py) | Stable Task 234 candidate model. — `Candidate`, `sample_id`, `action_description`, `source_uri` |
| [src/pipeline/video.py](src/pipeline/video.py) | Exact decoded-frame probing, splitting, and auditing for Task 234. — `VideoProbe`, `probe_video`, `canonical_dimension`, `render_segment` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_234`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-root` (required) | Destination for samples or a generation record |
| `--audit-output` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--require-complete-source` | Prepared input, model or cache location required by this implementation |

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

Run the checks in [eval/test_pipeline.py](eval/test_pipeline.py) and [eval/test_native_padding.py](eval/test_native_padding.py). They cover splitting, native pixel preservation, odd/even dimensions, rational frame rates and truncated-source rejection. Complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
