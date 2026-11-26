# Accelerated cardiac cine mri reconstruction

**“Reconstruct cardiac cine MRI from an undersampled acquisition while preserving anatomy and dynamics.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_484` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Medicine and life sciences (`MED`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-484) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | OCMR / Open-Access Multi-Coil k-Space Dataset for Cardiovascular MRI |
| Final data inventory | 837 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](scripts/generate.py#L31):

> Given an accelerated cardiac cine MRI video reconstructed from retrospectively undersampled multi-coil k-space with zero-filling artifacts, recover the clean fully sampled cardiac cine MRI video. Preserve the heart anatomy, cardiac motion across the full cine cycle, and temporal consistency while removing undersampling artifacts.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Reconstruct cardiac cine MRI from an undersampled acquisition while preserving anatomy and dynamics. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove artifacts from undersampled cardiac cine MRI while preserving cardiac anatomy and dynamics.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The OCMR adapter reads ISMRMRD acquisitions, constructs undersampled k-space variants and reconstructs paired root-sum-of-squares cine sequences with fixed cropping and normalization.

1. Sample assembly and validation: [scripts/generate.py](scripts/generate.py). Entry points include `SourceSlice`, `source_uris`, `source_files`, `read_ocmr_ismrmrd`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_484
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
| [`--input`](scripts/generate.py#L523) | Optional; source location or input identity |
| [`--input-dir`](scripts/generate.py#L524) | Optional; source location or input identity |
| [`--output`](scripts/generate.py#L525) | Optional; local destination |
| [`--stage`](scripts/generate.py#L526) | Optional; choices: ['validation', 'full'] |
| [`--source-s3-prefix`](scripts/generate.py#L533) | Optional; source location or input identity |
| [`--one-per-source-file`](scripts/generate.py#L536) | Optional; source location or input identity |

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
