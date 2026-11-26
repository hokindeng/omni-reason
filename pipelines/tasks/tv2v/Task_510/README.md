# Foreign frame intrusion repair

**“Repair a short interval of unrelated inserted frames while preserving the rest of the video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_510` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Temporal Gaps & Object Completion (`R3`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Object-centric and product scenes (`OBJ`); Transportation and mobility (`TRN`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-510) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 6 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L17):

> The Input is an 81-frame video in which one contiguous interval of 1 to 3 frames has been replaced by real frames from a different source video. Restore the original frames at that intrusion while preserving every other frame unchanged. Return a video with exactly the same resolution, frame rate, frame count, duration, and timeline as the Input.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Repair a short interval of unrelated inserted frames while preserving the rest of the video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Locate and repair brief intrusions of frames from another source while preserving all other content and timing.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A fixed manifest binds source and intrusion videos. The adapter constructs an 81-frame restoration pair with a one-to-three-frame foreign interval and checks the aligned original Target.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py). Entry points include `publisher_source_id`, `source_split`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Candidate`, `load_candidates`, `audit_pair`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_510
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--manifest`](scripts/generate.py#L23) | Required; prepared source/index selection |
| [`--source-cache`](scripts/generate.py#L24) | Required; local destination |
| [`--output-root`](scripts/generate.py#L25) | Required; local destination |
| [`--audit-output`](scripts/generate.py#L26) | Required; local destination |
| [`--expected-commit`](scripts/generate.py#L27) | Required |
| [`--num-samples`](scripts/generate.py#L28) | Optional; limit selected samples |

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
| `FRAME_COUNT` | 81 | [src/pipeline/config.py](src/pipeline/config.py#L12) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
