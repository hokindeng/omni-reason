# Instruction guided video object addition

**“Add the person, animal or object requested by the instruction at the specified location.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_151` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Human activities and interaction (`HUM`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-151) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | HiDream-ai/ReCo-Data |
| Pipeline version | `0.1.0` |
| Final data inventory | 115,645 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Add the person, animal or object requested by the instruction at the specified location.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_151
```

## Task definition

Keep unrequested scene content and motion consistent with the original clip. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Add the instructed person, animal or object at the specified location in the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The ReCo add-subset inventory binds publisher source/target pairs and instructions. Versioned archive-member reads preserve the native media; candidate checks and atomic sample I/O assemble the data without running a new editing model.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic native-pair Task 151 pipeline. — `Candidate`, `GenerationConfig`, `ReCoPipeline`, `basename` |
| [src/pipeline/inventory.py](src/pipeline/inventory.py) | Load and validate the immutable ReCo add-subset tar-member inventory. — `canonical_digest`, `Archive`, `Member`, `SourceInventory` |
| [src/pipeline/s3_source.py](src/pipeline/s3_source.py) | Version-bound S3 reads for ReCo config and uncompressed tar members. — `ReCoSource`, `make_s3_client`, `read_config`, `download_member` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen Task 151 identities and media contract. |
| [src/pipeline/sample_io.py](src/pipeline/sample_io.py) | Four-file validation, atomic publication, and create-only S3 upload. — `VideoFacts`, `probe_video`, `validate_sample`, `build_metadata` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_151`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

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
