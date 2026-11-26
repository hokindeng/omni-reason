# Motion expression referring segmentation

**“Segment the object described by appearance, motion or state and overlay a translucent red mask.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_156` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Transportation and mobility (`TRN`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-156) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | MeViSv2-text-GT |
| Pipeline version | `0.2.0` |
| Final data inventory | 24,593 samples; [task catalog](../../../../data/tasks.md) |

## Example

The source prompt template is in [src/pipeline/config.py](src/pipeline/config.py):

> Segment the object or objects described as "{expression}" throughout the video. In every frame, overlay a semi-transparent red mask that exactly covers the described object(s) wherever they are visible. Do not cover any other object, and keep everything else in the video unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_156
```

## Task definition

Follow the same referred object and its visible extent across the clip. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Locate the object described by appearance, motion or state, continuously segment its visible area and overlay a semitransparent red mask.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The MeViS adapter validates referring expressions and source candidates. It decodes the published run-length masks, excludes unsuitable expression cases and renders the aligned object-mask overlay target.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `Candidate`, `TaskPipeline`, `stable_key`, `write` |
| [src/pipeline/source.py](src/pipeline/source.py) | `expression_problem`, `ExpressionRecord`, `Exclusion`, `MeViSSource` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [src/pipeline/rle.py](src/pipeline/rle.py) | `decode_compressed_counts`, `normalized_rle`, `foreground_area`, `decode_rle` |
| [scripts/generate.py](scripts/generate.py) | `positive_int`, `non_negative_indices` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_156`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` | Extracted MeViS root containing train/ and valid_u/ |
| `--raw-s3-prefix` | Task 156 S3 Raw prefix containing train/ and valid_u/ |
| `--output-root` | Destination for samples or a generation record |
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

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_fast.py](tests/test_fast.py). Their scope includes presentation cadence is frozen at ten fps; frozen prompt is exact and has no trailing newline. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
