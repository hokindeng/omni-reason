# Walkthrough to floorplan reconstruction

**“Accumulate an indoor walkthrough into a top-down floorplan video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_243` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Spatial Mapping, Topology & Measurement (`G3`) |
| Observed scene domains | Built and spatial environments (`BUI`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-243) |
| Benchmark set | Transfer |
| Model inputs | Input video and instruction |
| Pipeline version | `2.2.0` |
| Final data inventory | 3,500 samples; [task catalog](../../../../data/tasks.md) |

## Example

The instruction recorded in the source is in [src/generator/config.py](src/generator/config.py):

> Reconstruct an online top-down floor plan from this indoor first-person walkthrough. This is an incremental spatial-mapping task: use only visual evidence available up to each video frame, and synchronously extend the map as new areas become observable. Show the observed portions of room floors together with their wall boundaries, doors, and windows; leave not-yet-observed space unknown. In the Target, all observed floor area uses one uniform muted-green fill, walls are thin near-white lines, doors are thick blue lines, and windows are thick yellow lines. The floor color does not encode room identity, semantics, or time. Keep the map in one stable top-down coordinate frame for the whole clip, preserve the walkthrough's left-right handedness, and never mirror the reconstructed layout. Output only the evolving floor-plan view: do not add a title, legend, labels, camera path, camera-trajectory visualization, depth map, surface-normal map, or the complete unseen layout in advance.

To inspect the task on an actual released sample, download the Transfer set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_243
```

## Task definition

Build the map causally from observations while preserving left/right handedness and a fixed coordinate convention. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Causally accumulate an indoor first-person walkthrough into an overhead floor-plan video while preserving handedness.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

A finite inventory defines 3,500 procedural houses. Deterministic path planning, first-person ray casting and online map rendering generate the paired views; an independent render audit validates geometry and causal mapping.

| Implementation | What to inspect |
| --- | --- |
| [src/generator/geometry.py](src/generator/geometry.py) | Geometry records shared by the procedural planner and renderer. — `Polygon`, `Segment`, `Scene`, `split_interior_doorways` |
| [src/generator/render.py](src/generator/render.py) | Deterministic path planner, first-person ray caster, and online map renderer. — `Transform`, `transform_for`, `plan_path`, `headings` |
| [src/generator/audit.py](src/generator/audit.py) | Independent render-audit construction and validation for Task 243. — `file_sha256`, `path_sha256`, `build_render_audit`, `validate_render_audit` |
| [src/generator/config.py](src/generator/config.py) | Stable Task 243 identity and human-facing prompt. |
| [src/generator/procedural.py](src/generator/procedural.py) | Finite deterministic inventory of 3,500 original procedural houses. — `split_for_index`, `Candidate`, `candidate_for_index`, `enumerate_candidates` |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task tv2v:Task_243`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--output` (required) | Destination for samples or a generation record |
| `--output-dir` (required) | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |
| `--output-dir` | Destination for samples or a generation record |
| `--num-samples` | Bounded selection; source preflight may still inspect more inputs |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Read `metadata.json` for source identity, media properties and task provenance. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_generator.py](tests/test_generator.py). Their scope includes worker count is bounded; single worker preserves candidate order. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
