# Robot manipulation local temporal corruption restoration

**“Restore the original temporal order without altering individual video-frame content.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_674` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Inverse Processes & Order Reconstruction (`Q1`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-674) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 1,562,797 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/pipeline.py#L25) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Restore the original temporal order without altering individual video-frame content. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Restore a shuffled video's original chronological order without changing its frame content.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The robot-video adapter binds an eligible source window, constructs the specified local temporal permutation and retains the chronological Target.

1. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `download_source`, `source_window_filter`, `encode`, `_validate_existing`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_674
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

The complete source package includes resources outside Git: `source_inventory.json`. Restore them through the [source-resource guide](../../../../docs/source-resources.md).

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--output-root`](scripts/generate.py#L21) | Required; local destination |
| [`--cache-root`](scripts/generate.py#L22) | Required; local destination |
| [`--inventory-path`](scripts/generate.py#L23) | exact external Full inventory; default is the sample candidate inventory |
| [`--inventory-sha256`](scripts/generate.py#L24) | required SHA-256 when --inventory-path is supplied |
| [`--num-samples`](scripts/generate.py#L28) | Optional; limit selected samples |

Original production paths may require pinned source versions, a clean exported code revision and access to the declared storage. Use the [template tutorial](../../../templates/README.md) to define a new task using your own material.

## Output and configuration

The formal sample layout is:

```text
<sample-id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Selected fixed constants from the implementation (different source branches may have different contracts):

| Constant | Value | Definition |
| --- | --- | --- |
| `FRAMES` | 180 | [src/pipeline/corruption.py](src/pipeline/corruption.py#L8) |
| `FPS` | 30 | [src/pipeline/corruption.py](src/pipeline/corruption.py#L9) |
| `WIDTH` | 640 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L20) |
| `HEIGHT` | 480 | [src/pipeline/pipeline.py](src/pipeline/pipeline.py#L21) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
