# Fire smoke spread evolution

**“Continue a fixed-camera wildfire sequence to show the smoke plume's subsequent spread.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_83` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Natural & System-State Forecasting (`D3`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-83) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | HPWREN FIgLib |
| Final data inventory | 182 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L19):

> Continue the fixed-camera wildfire video, showing how the visible smoke plume spreads and evolves.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue a fixed-camera wildfire sequence to show the smoke plume's subsequent spread. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue fixed-camera wildfire video, showing the smoke plume spreading and evolving over time.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The HPWREN FIgLib adapter orders source images by time, selects adjacent smoke-evolution windows and renders them as an aligned continuation pair.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py). Entry points include `total_source_observations`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `ArchiveCandidate`, `validate_task_sample`, `candidates`, `_render`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_83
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
| [`--raw-root`](scripts/generate.py#L24) | Optional; source location or input identity |
| [`--source-archive`](scripts/generate.py#L25) | Optional; source location or input identity |
| [`--output-root`](scripts/generate.py#L26) | Optional; local destination |
| [`--raw-s3-uri`](scripts/generate.py#L27) | Optional; source location or input identity |
| [`--num-samples`](scripts/generate.py#L28) | Process only the first N deterministic candidates |
| [`--decision-manifest`](scripts/generate.py#L30) | Optional; prepared source/index selection |
| [`--publish-stage`](scripts/generate.py#L32) | Optional; choices: ['local', 'gate-b', 'final'] |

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
