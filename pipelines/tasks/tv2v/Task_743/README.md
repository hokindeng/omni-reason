# Basketball pose track visualization

**“Overlay visible basketball players with identity-aligned 2D poses and tracking boxes.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_743` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Joints & Skeletal Structure (`G2`) |
| Observed scene domains | Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-743) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | SHOT: Group Intention Forecasting Dataset |
| Final data inventory | 1,855 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L8):

> Overlay every visible basketball player with the released 2D pose skeleton and identity-aligned tracking box throughout the same clip.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Overlay visible basketball players with identity-aligned 2D poses and tracking boxes. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay 2D pose skeletons and identity-consistent tracking boxes for visible players on the original basketball video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SHOT adapter binds video and tracking annotations, checks pose/box correspondence and renders synchronized overlays.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `load_inventory`, `ordered_candidates`, `source_paths`, `read_tracks`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_743
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--source-inventory`](scripts/generate.py#L17) | Required; prepared source/index selection |
| [`--source-cache`](scripts/generate.py#L18) | Required; local destination |
| [`--output`](scripts/generate.py#L19) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L20) | Optional; limit selected samples |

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

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
