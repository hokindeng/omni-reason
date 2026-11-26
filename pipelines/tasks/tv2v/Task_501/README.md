# Nexar dashcam pre event continuation

**“Continue a forward-facing dashcam video through the next second.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_501` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Scene & Process Continuation (`D1`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-501) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Nexar Collision Prediction; nexar-ai/nexar_collision_prediction |
| Final data inventory | 1,500 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L56):

> Continue the forward-facing dashcam scene through the next second, preserving the road layout, traffic participants, camera motion, and natural event progression.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue a forward-facing dashcam video through the next second. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Naturally continue the dashcam video for the next second from its final state.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Each Nexar training video provides adjacent, disjoint two-second Input and one-second Target windows. Positive clips anchor to the recorded event time; negative clips anchor to the final decoded frame, using exact rational source cadence.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `validate_manifest`, `load_raw_manifest`, `Candidate`, `candidates_from_manifest`.
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `candidate_windows`, `validate_sample`, `generate_sample`, `audit`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_501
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
| [`--num-samples`](scripts/generate.py#L34) | Optional; limit selected samples |
| [`--output-root`](scripts/generate.py#L36) | Required; local destination |
| [`--cache-root`](scripts/generate.py#L37) | Required; local destination |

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
Task checks are available in [tests/test_contract.py](tests/test_contract.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

The pinned source carries the custom Nexar Open Data License. Its retained source notice requires attribution, prohibits resale and includes restrictions on re-identification, deepfakes and malicious uses. The footage is forward-facing public-road video and may include visible faces or license plates; the pipeline adds no identity annotations. The recorded future is one observed continuation, and source event timestamps and capture defects are inherited from the source.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
