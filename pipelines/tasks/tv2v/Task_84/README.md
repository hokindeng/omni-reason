# Shadow consistency moving light

**“Relight a fixed scene through the specified sequence of discrete calibrated lighting states.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_84` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Style, Lighting & Weather Appearance (`E2`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-84) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | MIT Multi-Illumination in the Wild |
| Final data inventory | 1,015 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L37):

> Show the scene under the 25 calibrated light states in native direction-ID order. Treat them as discrete states with non-uniform angular jumps, not a smooth sweep. Keep the camera, geometry, materials, and textures fixed.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Relight a fixed scene through the specified sequence of discrete calibrated lighting states. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Relight a fixed scene through discrete lighting states in the specified sequence of directions.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The MIT Multi-Illumination adapter renders the 25 native direction IDs in their stated order. These are discrete states with nonuniform directional jumps, rather than a continuous moving-light simulation.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `SceneCandidate`, `validate_scene`, `render_videos`, `validate_task_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_84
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
| [`--raw-root`](src/pipeline/pipeline.py#L379) | Optional; source location or input identity |
| [`--output-root`](src/pipeline/pipeline.py#L380) | Optional; local destination |
| [`--raw-s3-uri`](src/pipeline/pipeline.py#L381) | Optional; source location or input identity |
| [`--num-samples`](src/pipeline/pipeline.py#L384) | Process only the first N deterministic candidates |
| [`--stage`](src/pipeline/pipeline.py#L387) | Optional; choices: ['local', 'validation', 'final'] |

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
| `FPS` | 8 | [src/pipeline/config.py](src/pipeline/config.py#L35) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [verification/test_gate_b_implementation.py](verification/test_gate_b_implementation.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
