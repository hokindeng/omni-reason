# Instruction guided video object replacement

**“Replace the specified person or object with the entity described in the instruction.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_153` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Human activities and interaction (`HUM`); Arts and animation content (`ART`); Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-153) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | HiDream-ai/ReCo-Data |
| Pipeline version | `0.1.0` |
| Final data inventory | 156,678 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Replace the specified person or object with the entity described in the instruction.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_153
```

## Task definition

Change the requested entity while preserving the rest of the scene and its temporal behavior. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Replace the specified person or object with the entity described by the text while preserving the rest of the scene.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The ReCo replace-subset inventory binds native publisher pairs. Prompt normalization and an explicit clarification policy resolve recorded ambiguities; versioned archive reads and sample validation preserve the underlying media identities.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic native-pair Task 153 pipeline. — `Candidate`, `GenerationConfig`, `ReCoPipeline`, `basename` |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | Load and validate the immutable ReCo replace-subset tar-member inventory. — `canonical_digest`, `Archive`, `Member`, `SourceInventory` |
| [src/pipeline/s3_source.py](src/pipeline/s3_source.py) | Version-bound S3 reads for ReCo config and uncompressed tar members. — `ReCoSource`, `make_s3_client`, `read_config`, `download_member` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 153 identities and media contract. |
| [src/pipeline/prompt_policy.py](src/pipeline/prompt_policy.py) | Versioned human-verified Prompt clarifications for ambiguous ReCo rows. — `PromptClarification`, `PromptClarificationPolicy`, `load_prompt_clarifications`, `apply_prompt_clarification` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_153`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--inventory` | Task-specific source/selection identity file |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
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
```

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
