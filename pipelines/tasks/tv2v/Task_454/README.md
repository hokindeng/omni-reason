# Libero language conditioned video continuation

**“Continue a robot scene so that the arm carries out the named tabletop operation.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_454` |
| Capability | Future Prediction & Conditioned Action (`D`) |
| Sub-capability | Goal- & Instruction-conditioned Action Generation (`D2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-454) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | LIBERO |
| Final data inventory | 6,500 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the source entry](scripts/generate.py) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue a robot scene so that the arm carries out the named tabletop operation. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the robot arm completing the specified tabletop manipulation from the input scene and language instruction.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The LIBERO adapter stages exact source versions and separates the initial agent-view frames from the continuation of the same recorded demonstration. It preserves the language task and source identity.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `Selection`, `SourceContext`, `load_selection_document`, `load_selection`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_454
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
| [`--selection`](scripts/generate.py#L45) | Optional; prepared source/index selection |
| [`--cache-root`](scripts/generate.py#L50) | Required; local destination |
| [`--output-root`](scripts/generate.py#L51) | Required; local destination |
| [`--expected-commit`](scripts/generate.py#L52) | Required |
| [`--num-samples`](scripts/generate.py#L57) | optional first-N deterministic pilot; formal sample and Full omit this |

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
| `SOURCE_FPS` | 20 | [src/pipeline/config.py](src/pipeline/config.py#L25) |
| `INPUT_FRAMES` | 20 | [src/pipeline/config.py](src/pipeline/config.py#L28) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_pipeline.py](tests/test_pipeline.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
