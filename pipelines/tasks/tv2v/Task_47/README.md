# Depth estimation

**“Convert each video frame into a temporally aligned pseudocolor depth visualization.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_47` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-47) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 5,640 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L11):

> Create a frame-aligned depth visualization while preserving the Input video's frame order, camera viewpoint, geometry, and temporal consistency. Within each clip, show the nearest valid surfaces in dark purple or blue. As distance from the camera increases, transition smoothly through cyan, green, and yellow, and show the farthest valid surfaces in dark red. Show missing or invalid depth in black.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Convert each video frame into a temporally aligned pseudocolor depth visualization. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert each video frame into a pseudocolor depth visualization that preserves scene geometry and temporal correspondence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source ledger defines depth candidates. The pipeline groups selected segments by source and processes them with the task's fixed depth-visualization contract.

1. Source identity and selection: [src/pipeline/sources.py](src/pipeline/sources.py). Entry points include `load_sequence`, `readable`, `readinto`, `read`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `selected_candidates`, `_candidate_for_frame`, `_generate_group`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_47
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
| [`--raw-root`](scripts/generate.py#L41) | Optional; source location or input identity |
| [`--output-root`](scripts/generate.py#L43) | local directory or commit-bound s3:// prefix |
| [`--num-samples`](scripts/generate.py#L49) | Optional; limit selected samples |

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

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_repair_contract.py](tests/test_repair_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
