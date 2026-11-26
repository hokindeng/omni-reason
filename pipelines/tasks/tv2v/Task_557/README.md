# Camouflaged animal bounding-box motion state visualization

**“Locate a camouflaged animal in every frame and encode its movement state in the bounding-box color.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_557` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Object & Query-point Tracking (`M1`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-557) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | MoCA: Moving Camouflaged Animals |
| Final data inventory | 141 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/config.py#L41) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Locate a camouflaged animal in every frame and encode its movement state in the bounding-box color. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Locate camouflaged animals frame by frame and show their movement states with tight bounding boxes and colors.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The MoCA adapter uses the source localization and movement-state information to render the per-frame bounding-box visualization.

1. Source identity and selection: [src/pipeline/inventory.py](src/pipeline/inventory.py). Entry points include `enumerate_candidates`, `build_inventory`, `select_gate_b`.
2. Sample assembly and validation: [scripts/generate.py](scripts/generate.py). Entry points include `generate_videos`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_557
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
| [`--source-root`](scripts/generate.py#L44) | Required; source location or input identity |
| [`--inventory`](scripts/generate.py#L45) | Required; prepared source/index selection |
| [`--output-root`](scripts/generate.py#L46) | Required; local destination |
| [`--stage`](scripts/generate.py#L47) | Required; choices: ['local', 'validation', 'full'] |
| [`--producing-commit`](scripts/generate.py#L48) | Required |
| [`--audit-output`](scripts/generate.py#L49) | Required; local destination |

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
Task checks are available in [tests/test_generate.py](tests/test_generate.py), [tests/test_inventory.py](tests/test_inventory.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
