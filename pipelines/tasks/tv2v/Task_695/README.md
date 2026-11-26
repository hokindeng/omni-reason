# Gaze conditioned egocentric interaction continuation

**“Use gaze markers to continue an egocentric interaction through the next grasp or placement.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_695` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Future Trajectories & Interaction Anticipation (`D4`) |
| Observed scene domains | Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-695) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | HD-EPIC |
| Final data inventory | 7,489 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Use gaze markers to continue an egocentric interaction through the next grasp or placement. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the gaze marker to continue egocentric interaction with the next object pickup or placement of a held object.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The HD-EPIC inventory binds the source clip and gaze-conditioned interaction. The generation path renders the paired continuation packet and validates its source identity.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `load_inventory`, `resolve_source`, `validate_packet`, `generate_one`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_695
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--candidate-inventory`](scripts/generate.py#L13) | Required; prepared source/index selection |
| [`--gaze-root`](scripts/generate.py#L14) | Required |
| [`--output-root`](scripts/generate.py#L15) | Required; local destination |
| [`--audit-output`](scripts/generate.py#L18) | Optional; local destination |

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
| `FPS` | 30 | [src/pipeline/config.py](src/pipeline/config.py#L7) |
| `WIDTH` | 1408 | [src/pipeline/config.py](src/pipeline/config.py#L8) |
| `HEIGHT` | 1408 | [src/pipeline/config.py](src/pipeline/config.py#L9) |
| `FRAMES` | 120 | [src/pipeline/config.py](src/pipeline/config.py#L10) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
