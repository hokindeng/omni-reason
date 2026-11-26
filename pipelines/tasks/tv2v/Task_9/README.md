# Old film restoration

**“Remove the specified additive noise or motion blur while retaining the original video content.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_9` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Fidelity & Acquisition-signal Restoration (`R1`) |
| Observed scene domains | Human activities and interaction (`HUM`); Arts and animation content (`ART`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-9) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | REDS (REalistic and Dynamic Scenes); Vimeo-90K (denoising split) |
| Final data inventory | 9,174 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L49):

> Remove the motion blur from this video and restore a sharp version. Preserve the exact scene content, frame order, motion, colours, textures, resolution, and framing; do not crop, recolour, add, or remove anything.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Remove the specified additive noise or motion blur while retaining the original video content. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove the specified additive noise or motion blur while preserving the video's content and motion.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The two source paths assemble REDS blurry/sharp pairs and Vimeo-90K noisy/clean pairs. Each path preserves its own native frame-window contract.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Candidate`, `encode_frames`, `validate_task_sample`, `readable`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_9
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
| [`--raw-root`](scripts/generate.py#L48) | Optional; source location or input identity |
| [`--output-root`](scripts/generate.py#L49) | Optional; local destination |
| [`--raw-uri`](scripts/generate.py#L50) | Optional; source location or input identity |
| [`--num-samples`](scripts/generate.py#L52) | Process only the first N deterministic candidates, including valid skipped samples |
| [`--stage`](scripts/generate.py#L62) | Use local for an independent run; other values preserve the original production-stage contract |
| [`--range-cache-root`](scripts/generate.py#L93) | Optional; local destination |
| [`--source-inventory`](scripts/generate.py#L94) | Local copy of the exact versioned source inventory |
| [`--source-inventory-sha256`](scripts/generate.py#L99) | Manifest-bound SHA-256 of --source-inventory |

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
| `FPS` | 10 | [src/pipeline/config.py](src/pipeline/config.py#L32) |
| `WIDTH` | 640 | [src/pipeline/config.py](src/pipeline/config.py#L33) |
| `WINDOW_FRAMES` | 20 | [src/pipeline/config.py](src/pipeline/config.py#L41) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
