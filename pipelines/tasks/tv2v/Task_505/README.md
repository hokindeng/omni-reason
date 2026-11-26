# Collision event causal annotation

**“Annotate object collisions over time with identity-colored contours and highlighted regions.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_505` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Contact & Interaction States (`M3`) |
| Observed scene domains | Physical and scientific systems (`SCI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-505) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | Declared by [the task implementation](scripts/generate.py) |
| Final data inventory | 13,659 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](prompt.txt):

> Watch the simulated scene and annotate its collision events. Give each object a constant identity-colored outline that fades in shortly before it collides. On each collision frame, highlight the image regions of both colliding objects. Use the visible object contours to place these approximate region annotations; do not mark an exact physical contact point. Keep the original scene, timing, viewpoint, and motion unchanged. If nothing collides, add no collision annotations.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Annotate object collisions over time with identity-colored contours and highlighted regions. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Identify object collisions and annotate their timing with identity-colored outlines and regional highlights.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The renderer decodes object masks, rasterizes the event annotations and independently measures the resulting frame-aligned overlays.

1. Source identity and selection: [src/pipeline/source.py](src/pipeline/source.py). Entry points include `Sources`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `encode_video`, `audit_output`.
3. Sample assembly and validation: [scripts/generate.py](scripts/generate.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Main samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_505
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
| [`--source-root`](scripts/generate.py#L16) | Optional; source location or input identity |
| [`--output`](scripts/generate.py#L19) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L20) | Optional; limit selected samples |
| [`--selection`](scripts/generate.py#L21) | Optional; prepared source/index selection |
| [`--raw-uri`](scripts/generate.py#L23) | Optional; source location or input identity |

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
