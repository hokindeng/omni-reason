# Temporal focus breathing correction

**“Correct focus-breathing scale oscillation using a stable tight field of view.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_658` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Imaging Geometry Correction (`R2`) |
| Observed scene domains | Built and spatial environments (`BUI`); Transportation and mobility (`TRN`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-658) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 3,200 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/config.py#L119) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Correct focus-breathing scale oscillation using a stable tight field of view. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Correct only focus-breathing scale pulsation, maintaining stable scale at the tightest field of view.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SA-V source inventory defines valid windows. A deterministic FFmpeg zoom/filter path creates the breathing/restoration pair and checks source-window geometry.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `SourceRef`, `validate_source_window`, `_validated_member`, `discover_sources`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `render_pair`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `GenerateOptions`, `_load_object`, `_validate_probe`, `validate_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_658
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
| [`--candidate-inventory`](scripts/generate.py#L34) | Required; prepared source/index selection |
| [`--raw-root`](scripts/generate.py#L36) | Required; source location or input identity |
| [`--output-root`](scripts/generate.py#L37) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L38) | Optional; limit selected samples |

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
Task checks are available in [eval/test_pipeline.py](eval/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
