# Composite video dot crawl removal

**“Remove composite-video dot crawl and luma/chroma crosstalk while preserving scene content.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_540` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Video and board games (`GAM`); Documents, interfaces, and symbolic systems (`DIG`); Transportation and mobility (`TRN`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-540) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 8 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/pipeline.py#L16):

> Remove composite-video dot crawl, cross-colour and cross-luma artifacts while preserving the source content, motion, framing and timing.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Remove composite-video dot crawl and luma/chroma crosstalk while preserving scene content. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Faithfully repair dot-crawl and luminance/chrominance crosstalk artifacts in composite video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The pipeline uses immutable real-video inputs and a bounded-memory paired H.264 path to construct the composite-video restoration examples.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `generate_candidate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_540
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
| [`--source-root`](scripts/generate.py#L16) | Required; source location or input identity |
| [`--output-dir`](scripts/generate.py#L17) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L18) | Optional; limit selected samples |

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
| `FPS` | 29.97 | [src/pipeline/config.py](src/pipeline/config.py#L7) |
| `WIDTH` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L8) |
| `HEIGHT` | 360 | [src/pipeline/config.py](src/pipeline/config.py#L9) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_cvbs.py](tests/test_cvbs.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
