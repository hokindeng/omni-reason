# Adsorbate catalyst relaxation continuation

**“Continue an adsorbate-catalyst atomic-relaxation trajectory from its observed initial snapshots.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_598` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Natural & System-State Forecasting (`D3`) |
| Observed scene domains | Physical and scientific systems (`SCI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-598) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Open Catalyst 2020 (OC20) |
| Final data inventory | 8,758 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L18):

> Continue the observed adsorbate-catalyst atomic relaxation using the subsequent recorded optimization snapshots from the same system.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue an adsorbate-catalyst atomic-relaxation trajectory from its observed initial snapshots. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the atomic relaxation optimization sequence for the same adsorbate-catalyst system.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The OC20 adapter verifies the source archive, selects subsequent recorded optimization snapshots of the same system and renders a consistent atomic view.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `_read_structure`, `_annotation_inventory`, `_verify_source_archive`, `prepare_source`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_source_locations`, `_validate_task_relationship`, `validate_sample`, `generate_one`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_598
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
| [`--inventory`](scripts/generate.py#L24) | Optional; prepared source/index selection |
| [`--output-dir`](scripts/generate.py#L28) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L29) | Optional; limit selected samples |
| [`--selection`](scripts/generate.py#L30) | Optional; prepared source/index selection |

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
| `WIDTH` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L27) |
| `HEIGHT` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L28) |
| `FPS` | 3 | [src/pipeline/config.py](src/pipeline/config.py#L29) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_duration_contract.py](tests/test_duration_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
