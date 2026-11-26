# HMI vector magnetic field to AIA 171 EUV translation

**“Translate a solar vector-magnetic-field sequence into its time-paired 171 Å extreme-ultraviolet sequence.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_493` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Physical and scientific systems (`SCI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-493) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 4,344 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L18):

> Translate this HMI Bx/By/Bz magnetic-field video into the corresponding AIA 171Å EUV coronal video at the nearest real observation within 60 seconds of each HMI observation, using the fixed task normalization. Each frame represents a real observation; intervals may be irregular and are at most one hour within the same annual source sequence. Preserve the paired observation order. Do not forecast, interpolate, repeat frames, cross an annual source sequence, or synthesize solar activity.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Translate a solar vector-magnetic-field sequence into its time-paired 171 Å extreme-ultraviolet sequence. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert solar vector-magnetic-field observations into temporally paired 171-angstrom extreme-ultraviolet coronal observations.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The fixed raw inventory pairs HMI Bx/By/Bz observations with nearby AIA 171 Å observations. Separate physical display transforms render the Input and Target before deterministic encoding.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Source`, `read`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `encode`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `validate_sample`, `generate_one`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_493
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
| [`--num-samples`](scripts/generate.py#L26) | Optional; limit selected samples |
| [`--source-lock`](scripts/generate.py#L30) | Optional; source location or input identity |
| [`--cache-dir`](scripts/generate.py#L31) | Optional; local destination |
| [`--cache-gib`](scripts/generate.py#L32) | Optional; local destination |
| [`--output`](scripts/generate.py#L33) | Optional; local destination |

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
| `FRAME_COUNT` | 81 | [src/pipeline/config.py](src/pipeline/config.py#L5) |
| `FPS` | 10 | [src/pipeline/config.py](src/pipeline/config.py#L6) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
