# Document layout role visualization

**“Progressively show document-layout regions and their counts in the requested category order.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_239` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Grounding, Matching & Relations (`P2`) |
| Observed scene domains | Documents, interfaces, and symbolic systems (`DIG`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-239) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | DocLayNet core 1.0.0 |
| Pipeline version | `0.3.0` |
| Final data inventory | 1,200 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Progressively show document-layout regions and their counts in the requested category order.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_239
```

## Task definition

Preserve the page and use the true layout roles rather than changing its content. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Cumulatively display region boxes and a count legend in the specified class order, following the document's natural layout.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A frozen DocLayNet manifest binds page images and annotations. Rendering resizes the 1025 × 1025 page to 1024 × 1024, accumulates role-specific boxes and count legends, and derives frame count from the roles present. The reveal order is semantic category order, not document reading order.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Task 239 generation orchestration. — `sample_id`, `prompt_for_annotations`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | Frozen-manifest loading and source verification. — `canonical_annotations`, `annotation_digest`, `validate_record`, `validate_frozen_source_uri` |
| [core/sample.py](core/sample.py) | Task-agnostic four-file media and atomic local-write helpers. — `probe_video`, `TaskSample`, `validate_sample`, `write_sample` |
| [src/pipeline/render.py](src/pipeline/render.py) | Deterministic H.264 rendering for static pages and progressive overlays. — `load_page`, `present_roles`, `role_annotation_counts`, `expected_frame_count` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task-wide constants for Task 239. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_239`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--manifest` (required) | Task-specific source/selection identity file |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output` (required) | Destination for samples or a generation record |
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
```

Media constants declared by this source: `WIDTH: 1024`, `HEIGHT: 1024`, `FPS: 12`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
