# Monocular video to 3d human mesh recovery

**“Recover the main person's temporally coherent 3D body mesh and render it from the original camera viewpoint.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_507` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | 3D Shape & Pose (`G4`) |
| Observed scene domains | Arts and animation content (`ART`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-507) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | AIST++ / AIST Dance Video Database (Task_171 Raw reuse) |
| Final data inventory | 9,930 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L44):

> Recover the principal person's temporally coherent 3D body mesh throughout the monocular video and render only the predicted shaded light-gray mesh on a black background in the original camera view. Preserve the source framing, timing, and camera projection, but do not retain the source person, scene, a binary mask, cut-out, skeleton, global-view animation, or audio.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Recover the main person's temporally coherent 3D body mesh and render it from the original camera viewpoint. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Recover the main person's temporally coherent 3D body mesh from monocular video and render it separately from the original camera viewpoint.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The AIST/AIST++ adapter resolves the paired source video and camera/mesh data, renders the isolated body mesh in camera coordinates and checks the media pairing.

1. Source identity and selection: [src/pipeline/sources.py](src/pipeline/sources.py). Entry points include `full_candidate_indices`, `Candidate`, `download_exact`, `resolve_pairing_audit`.
2. Sample assembly and validation: [scripts/generate.py](scripts/generate.py). Entry points include `load_assets`, `validate_existing_sample`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_507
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
| [`--gvhmr-root`](scripts/generate.py#L32) | Required |
| [`--checkpoint`](scripts/generate.py#L33) | Required |
| [`--asset-manifest`](scripts/generate.py#L34) | Required; prepared source/index selection |
| [`--cache-root`](scripts/generate.py#L35) | Required; local destination |
| [`--output-root`](scripts/generate.py#L36) | Required; local destination |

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
| `SOURCE_FPS` | 60 | [src/pipeline/config.py](src/pipeline/config.py#L28) |
| `WIDTH` | 1920 | [src/pipeline/config.py](src/pipeline/config.py#L32) |
| `HEIGHT` | 1080 | [src/pipeline/config.py](src/pipeline/config.py#L33) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The included checks exercise task-specific behavior; complete production regeneration requires the original inputs.
Task checks are available in [tests/test_config.py](tests/test_config.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
