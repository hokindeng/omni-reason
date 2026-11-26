# Speech to sign

**“Translate the English subtitle content into a semantically matching sign-language performance.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_22` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Language, Vision & Symbol Transcription (`X2`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-22) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Source | How2Sign |
| Pipeline version | `1.4.2` |
| Final data inventory | 16,316 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Generate the signing performance that corresponds exactly to the visible English subtitle. Preserve the subtitle text and timing, and reveal the signer performing the matching sign language.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_22
```

## Task definition

Match the sentence meaning to the corresponding signer video. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Translate the video's English subtitles into a semantically matching sign-language performance.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The How2Sign adapter inventories aligned sentence/sign clips and source media facts. Deterministic generation builds the subtitle-bearing input and matched sign-video target with stable sample identity.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic How2Sign sentence-to-sign sample pipeline. — `Candidate`, `probe_video`, `Task22Pipeline`, `sample_id` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | `positive`, `non_negative` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_22`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output-root` | Destination for samples or a generation record |
| `--num-samples` | Generate/resume the first N candidates in deterministic global order |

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

Media constants declared by this source: `WIDTH: 1280`, `HEIGHT: 720`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

This snapshot contains no standalone test module in the task's tests directory; validation logic is in the implementation and its audit helpers. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
