# TartanAir depth heatmap overlay editing

**“Overlay a near-red/far-blue depth heatmap on RGB video with matching scene geometry and timing.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_502` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-502) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | TartanAir v1 |
| Final data inventory | 4,350 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Overlay a near-red/far-blue depth heatmap on RGB video with matching scene geometry and timing. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Visualize relative scene distance on RGB video with a near-red/far-blue heatmap while preserving temporal correspondence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The TartanAir adapter uses metric depth paired with the RGB frames to render a deterministic heatmap overlay.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Candidate`, `load_raw_manifest`, `_download_raw_object`, `_extracted_pair`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `select_candidates`, `validate_task_record`, `render_candidate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_502
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--raw-root`](src/pipeline/pipeline.py#L84) | Read an extracted TartanAir fixture/source for diagnostic cataloging; formal generation requires --raw-manifest. |
| [`--raw-manifest`](src/pipeline/pipeline.py#L92) | Sealed Raw S3 object manifest produced by scripts/stage_raw.py. |
| [`--raw-cache`](src/pipeline/pipeline.py#L97) | Optional; local destination |
| [`--output-root`](src/pipeline/pipeline.py#L102) | Optional; local destination |
| [`--num-samples`](src/pipeline/pipeline.py#L115) | Generate deterministic first N, including valid resumed samples. |
| [`--prune-raw-cache`](src/pipeline/pipeline.py#L135) | After each archive pair completes, remove its pipeline-owned archives and extraction cache to bound worker disk usage. |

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
