# LAIA trajectory preserving clear to hard rain driving translation

**“Change a clear-weather driving video into the corresponding heavy-rain scene.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_585` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Style, Lighting & Weather Appearance (`E2`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-585) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | LAIA v1.0 |
| Final data inventory | 16,312 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L25):

> Transform this clear-weather driving video into the corresponding heavy-rain driving video. Keep the road scene, all vehicles and their trajectories, camera motion, geometry, frame count, frame order, and timing exactly unchanged.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Change a clear-weather driving video into the corresponding heavy-rain scene. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Convert sunny driving video into heavy-rain conditions while preserving the road scene and driving sequence.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

LAIA ClearNoon and HardRainNoon source frames provide paired supervision. The adapter checks exact frame correspondence rather than synthesizing new weather targets.

1. Source identity and selection: [src/pipeline/inventory.py](src/pipeline/inventory.py). Entry points include `Candidate`, `load_inventory`, `select_candidates`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_read_frames`, `validate_sample_directory`, `_generate_one`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_585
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
| [`--inventory`](scripts/generate.py#L45) | Optional; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L46) | Required; local destination |
| [`--cache-root`](scripts/generate.py#L47) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L49) | Optional; limit selected samples |
| [`--stage`](scripts/generate.py#L51) | Optional; choices: ['local', 'validation', 'full'] |
| [`--expected-commit`](scripts/generate.py#L52) | Required |
| [`--audit-output`](scripts/generate.py#L55) | Optional; local destination |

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
| `FPS` | 10 | [src/pipeline/config.py](src/pipeline/config.py#L30) |
| `WINDOW_FRAMES` | 81 | [src/pipeline/config.py](src/pipeline/config.py#L31) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_contract.py](tests/test_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
