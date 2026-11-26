# Physinone rgb instance mask overlay

**“Overlay moving foreground instances with contour-aligned masks whose colors remain stable over time.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_668` |
| Capability | Identity, Motion & Interaction (`M`) |
| Sub-capability | Temporal Instance Segmentation & Mask Propagation (`M4`) |
| Observed scene domains | Transportation and mobility (`TRN`); Built and spatial environments (`BUI`); Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-668) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | PhysInOne |
| Final data inventory | 11,164 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instructions vary with the selected source record; [the per-sample instruction builder](src/pipeline/pipeline.py#L28) defines their construction. The actual instruction is stored in each sample’s `prompt.txt`.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Overlay moving foreground instances with contour-aligned masks whose colors remain stable over time. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Overlay boundary-aligned instance masks on moving foreground objects in each frame, maintaining a constant color across frames.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

PhysInOne RGB and segmentation frames provide the target overlays. Dynamic identities receive fixed colors, and synchronized frame intervals follow the source's complete-sequence segmentation policy.

1. Source identity and selection: [src/pipeline/sources.py](src/pipeline/sources.py). Entry points include `Candidate`, `select_gate_b`, `load_candidates`.
2. Transformation and rendering: [src/pipeline/render.py](src/pipeline/render.py). Entry points include `render_pair`.
3. Sample assembly and validation: [src/pipeline/pipeline.py](src/pipeline/pipeline.py). Entry points include `SegmentedCandidate`, `segment_candidates`, `source_time_bounds`, `select_candidates`.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_668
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
| [`--raw-root`](scripts/generate.py#L19) | Required; source location or input identity |
| [`--output-dir`](scripts/generate.py#L20) | Required; local destination |
| [`--num-samples`](scripts/generate.py#L21) | Optional; limit selected samples |
| [`--shard-count`](scripts/generate.py#L25) | Optional |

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
Task checks are available in [tests/test_task668.py](tests/test_task668.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

The retained PhysInOne source declaration is CC-BY-NC-4.0. Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
