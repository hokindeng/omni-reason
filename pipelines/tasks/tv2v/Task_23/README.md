# Video outpainting

**“Complete masked video borders while preserving visible content and motion.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_23` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-23) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Pipeline version | `0.2.7` |
| Final data inventory | 179,615 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Complete masked video borders while preserving visible content and motion.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_23
```

## Task definition

Fill the missing surroundings coherently without altering the observed region. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Complete the scene in masked video borders while preserving visible content and existing motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The outpainting inventory fixes non-overlapping source windows and version identities. Media rendering constructs the masked input and complete target, while prompt construction describes the requested boundary completion.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | `build_prompt`, `Candidate`, `validate_non_overlapping`, `validate_version_binding` |
| [src/pipeline/media.py](src/pipeline/media.py) | `run`, `probe`, `render_pair` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_23`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--source-prefix` | Prepared input, model or cache location required by this implementation |
| `--candidate-manifest` | JSON candidate manifest; takes precedence over --source-prefix |
| `--output-dir` | Destination for samples or a generation record |
| `--dataset-name` | See the argument declaration for its exact accepted value |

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

Included checks: [tests/test_pipeline.py](tests/test_pipeline.py). Their scope includes prompt states input and output pixel dimensions; touching half open windows are valid. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
