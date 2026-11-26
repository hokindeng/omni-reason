# First frame guided single object video segmentation

**“Track the object identified by the first-frame mask and highlight its visible region in every frame.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_182` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-182) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video and instruction |
| Source | FudanCVL/MOSEv2 |
| Pipeline version | `0.4.2` |
| Final data inventory | 8,427 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/pipeline/config.py](src/pipeline/config.py):

> Track the object indicated by the cyan-green overlay in the first frame. In every frame where it is visible, highlight that same object with the same cyan-green translucent overlay; when it is not visible, leave the original RGB frame unchanged.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_182
```

## Task definition

Preserve the same object identity and original video while following its changing visible extent. The target is supervision and evaluation material and is not supplied as an additional model input.

This is the TV2V task: the first-frame query belongs to the input construction, rather than a separate RV2V Reference argument.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Track the same object from its first-frame mask and highlight its visible region in every frame.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The MOSEv2 adapter prepares pinned raw data and a deterministic object/window inventory. Generation combines RGB frames and the selected object's publisher masks into the first-frame-guided input and continuous target overlay.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/pipeline.py](src/pipeline/pipeline.py) | Deterministic MOSEv2 RGB-to-single-object-overlay V2V conversion. — `validate_task_sample`, `generate` |
| [src/pipeline/source.py](src/pipeline/source.py) | Pinned MOSEv2 Raw preparation and deterministic candidate inventory. — `Candidate`, `prepare_raw_cache`, `load_candidates`, `load_candidates_from_inventory` |
| [src/pipeline/config.py](src/pipeline/config.py) | Task implementation and argument handling |
| [scripts/generate.py](scripts/generate.py) | Task implementation and argument handling |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_182`. Its original location settings are `__OMNI_TV2V_BUCKET__`; provide them through the configuration file, without editing task logic. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--raw-root` (required) | Prepared input, model or cache location required by this implementation |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--inventory-json` | Task-specific source/selection identity file |
| `--source-inventory-json` | reuse an exact frozen full-source census produced by --audit-only |
| `--allow-partial-source` | Prepared input, model or cache location required by this implementation |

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
