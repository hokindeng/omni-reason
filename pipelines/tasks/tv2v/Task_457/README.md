# CLEVRER counterfactual event visualization

**“Answer a counterfactual collision question by adding numbered red/green outcome panels to the original physics video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_457` |
| Capability | Constraint Reasoning, Assessment & Correction (`Q`) |
| Sub-capability | Causal, Counterfactual & Rule Reasoning (`Q2`) |
| Observed scene domains | Physical and scientific systems (`SCI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-457) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](src/pipeline/pipeline.py) |
| Final data inventory | 15,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L27):

> Watch the complete synthetic-physics video and answer the official counterfactual question. For every listed candidate event, determine whether it would happen if the object specified in the question were removed. Each candidate event below has a one-based Event number. Produce the same complete video with a compact static bottom panel containing one large numbered square for each Event. Color a square green when that Event happens in the official what-if outcome and red when it does not happen. Put only the number inside each square; do not add status words. Treat the colors as final official what-if outcomes, not observed-video timestamps. Do not change the underlying scene, animate the colors, or invent event times.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Answer a counterfactual collision question by adding numbered red/green outcome panels to the original physics video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Infer candidate collision outcomes after the specified object is removed and overlay a static numbered red/green panel on the original video.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

CLEVRER candidate events and their official counterfactual outcomes are converted into static numbered tiles. The original scene remains visible; the answer is an annotation of the recorded scene, not a newly simulated counterfactual rollout.

1. Source identity and selection: [src/pipeline/candidates.py](src/pipeline/candidates.py). Entry points include `_load_json`, `_source_index`, `_observed_collision_pairs`, `_candidate_for_question`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `render_frame`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_load_raw_snapshot`, `validate_sample_dir`, `generate_candidate`, `gate_b_selection_coverage`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_457
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_AWS_ACCOUNT__`, `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--raw-root`](scripts/generate.py#L41) | Required; source location or input identity |
| [`--candidate-inventory`](scripts/generate.py#L42) | Required; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L43) | Required; local destination |
| [`--audit-output`](scripts/generate.py#L44) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L46) | Optional; limit selected samples |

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
