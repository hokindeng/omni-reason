# Sparse frame motion restoration

**“Restore motion at repeated frozen-frame positions while preserving valid source frames.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_91` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Temporal Gaps & Object Completion (`R3`) |
| Observed scene domains | Human activities and interaction (`HUM`); Object-centric and product scenes (`OBJ`); Sports and exercise (`SPT`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-91) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 67,442 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L7):

> The Input is a 2-second video in which approximately 40% of temporal positions across three intervals have been replaced by repeated frozen frames. Restore plausible continuous motion at those positions while preserving every original visible frame unchanged. Return a video with exactly the same duration, frame rate, frame count, resolution, and timeline as the Input.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Restore motion at repeated frozen-frame positions while preserving valid source frames. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Repair repeated frozen frames with plausible continuous motion while preserving the original valid frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The manifest-driven pipeline expands exact two-second windows, constructs the frozen-position corruption and pairs it with the original ordered video.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Candidate`, `_materialize_source`, `load_candidates`, `load_publish_candidates`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_91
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
| [`--manifest`](scripts/generate.py#L21) | Optional; prepared source/index selection |
| [`--publish-manifest`](scripts/generate.py#L21) | Optional; prepared source/index selection |
| [`--source-cache`](scripts/generate.py#L21) | Required; local destination |
| [`--output-root`](scripts/generate.py#L21) | Required; local destination |
| [`--audit-output`](scripts/generate.py#L21) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L21) | Optional; limit selected samples |
| [`--expected-commit`](scripts/generate.py#L21) | Required |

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
Task checks are available in [tests/test_config.py](tests/test_config.py), [tests/test_publish_manifest.py](tests/test_publish_manifest.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
