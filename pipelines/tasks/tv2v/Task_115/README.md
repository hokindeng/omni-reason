# Video semantic segmentation

**“Convert video into temporally aligned semantic segmentation using the instructed class colors.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_115` |
| Capability | Semantic Perception & Understanding (`P`) |
| Sub-capability | Semantic Segmentation & Foreground Extraction (`P1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Human activities and interaction (`HUM`); Transportation and mobility (`TRN`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-115) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | VSPW-480P |
| Pipeline version | `0.6.0` |
| Final data inventory | 2,495 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Convert video into temporally aligned semantic segmentation using the instructed class colors.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_115
```

## Task definition

Keep the output label geometry and timing aligned to the input, with the specified category palette. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert each video frame into a spatially and temporally aligned semantic segmentation label map using the specified class colors.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The VSPW loader discovers source frames and label masks. Official category names define the prompt; a fixed palette colorizes labels, and paired media encoding audits frame count and alignment.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `TaskPipeline`, `inventory`, `select`, `inventory_report` |
| [src/pipeline/source.py](src/pipeline/source.py) | `FramePair`, `SequenceRecord`, `Exclusion`, `VSPWSource` |
| [src/pipeline/media.py](src/pipeline/media.py) | `MediaAudit`, `encode_and_audit_pair`, `as_dict` |
| [src/pipeline/config.py](src/pipeline/config.py) | `PipelineConfig`, `validate` |
| [src/pipeline/palette.py](src/pipeline/palette.py) | `colorize` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_115`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Extracted root containing VSPW_480p/ (use scripts/stage_raw.py for S3) |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

The original source is the extracted VSPW_480p layout. Having benchmark samples alone does not supply the complete raw corpus needed by this production entry.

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

Media constants declared by this source: `FRAME_COUNT: 45`, `FPS: 15`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_prompt.py](tests/test_prompt.py). Their scope includes exact sample subset uses category names; rejects empty duplicate unsorted or unknown labels. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
