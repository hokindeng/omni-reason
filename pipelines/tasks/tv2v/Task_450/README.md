# Objaverse upper hemisphere to full sphere orbit completion

**“Continue an object-orbit camera trajectory to reveal the bottom of the same object and inverted views.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_450` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Novel-view & Camera-path Synthesis (`V1`) |
| Observed scene domains | Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-450) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | Objaverse 1.0 CC-BY |
| Final data inventory | 18,346 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/config.py#L13):

> Continue moving the camera to show the bottom of the object and inverted views.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Continue an object-orbit camera trajectory to reveal the bottom of the same object and inverted views. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Continue the orbiting camera shot to show the same object's underside and inverted views.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

Verified Objaverse geometry is loaded into a normalized scene. The renderer constructs a deterministic camera orbit and checks that the completed orbit retains the decoded Input prefix.

1. Source identity and selection: [src/config.py](src/config.py). Entry points include `validate_candidate_index`, `canonical_render_configuration`.
2. Transformation and rendering: [src/render.py](src/render.py). Entry points include `load_normalized_scene`, `render_frames`, `encode_video`.
3. Sample assembly and validation: [src/generator.py](src/generator.py). Entry points include `_render_consensus`, `generate_candidate`, `generate_dataset`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_450
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies with [scripts/install_runtime.py](scripts/install_runtime.py): it installs [requirements.txt](requirements.txt), adds the pinned `pyrender==0.1.45` renderer (installed without its outdated PyOpenGL pin) and runs a textured smoke test. From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--source-root`](scripts/generate.py#L35) | verified Objaverse root containing tools/release/metadata/ and object-paths.json.gz |
| [`--asset-inventory`](scripts/generate.py#L40) | Required; prepared source/index selection |
| [`--asset-root`](scripts/generate.py#L41) | Required |
| [`--output-root`](scripts/generate.py#L42) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L43) | Optional; limit selected samples |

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
| `WIDTH` | 256 | [src/config.py](src/config.py#L20) |
| `HEIGHT` | 256 | [src/config.py](src/config.py#L21) |
| `FPS` | 12 | [src/config.py](src/config.py#L22) |
| `INPUT_FRAMES` | 36 | [src/config.py](src/config.py#L23) |
| `TARGET_FRAMES` | 84 | [src/config.py](src/config.py#L24) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_generator.py](tests/test_generator.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
