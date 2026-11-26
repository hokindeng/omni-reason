# Instruction guided weather editing

**“Change weather, time-of-day lighting and related atmospheric effects while retaining the original scene and main activity.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_445` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Style, Lighting & Weather Appearance (`E2`) |
| Observed scene domains | Human activities and interaction (`HUM`); Built and spatial environments (`BUI`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-445) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | RefVideo6M/RefVideo6M |
| Final data inventory | 49,233 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](scripts/build_source_inventory.py#L166) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Change weather, time-of-day lighting and related atmospheric effects while retaining the original scene and main activity. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Change the weather, time-of-day lighting and related environmental effects according to the instruction while preserving the original scene and main activities.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The source inventory selects weather-editing pairs from RefVideo6M. The semantic admission code separates weather/time-of-day effects from seasonal edits before original paired media are materialized.

1. Source identity and selection: [src/pipeline/inventory.py](src/pipeline/inventory.py). Entry points include `Candidate`, `load_inventory`, `select_candidates`.
2. Transformation and rendering: [src/pipeline/semantics.py](src/pipeline/semantics.py). Entry points include `classify_instruction`, `classify_instruction_list`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `_matches_candidate`, `_validate_existing`, `generate`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_445
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Provide the required location settings `__OMNI_TV2V_BUCKET__`. Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

The complete source package includes resources outside Git: `source_manifests/2026-09-03_refvideo6m-weather-inventory.json.gz`. Restore them through the [source-resource guide](../../../../docs/source-resources.md).

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--inventory`](scripts/generate.py#L69) | Optional; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L70) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L72) | Optional; limit selected samples |
| [`--stage`](scripts/generate.py#L74) | Optional; choices: ['local', 'validation', 'full'] |
| [`--audit-output`](scripts/generate.py#L78) | Optional; local destination |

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
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
