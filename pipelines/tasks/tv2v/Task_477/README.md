# GOES IR to lightning flash extent density

**“Reconstruct concurrent lightning flash-extent density on the same grid and timeline as an infrared cloud video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_477` |
| Capability | Cross-modal & Representation Translation (`X`) |
| Sub-capability | Cross-Sensor & Physical-Field Mapping (`X1`) |
| Observed scene domains | Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-477) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | NOAA GOES-16 ABI L1b Radiances and GLM L2 Lightning Detections: Events, Groups, and Flashes |
| Final data inventory | 10,000 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate.py](scripts/generate.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L48):

> Reconstruct the synchronized GOES-16 GLM Flash Extent Density (FED) video from the GOES-16 ABI Band 13 infrared cloud video on the same 2 km fixed-grid tile and timeline. Each target frame represents footprint-weighted observed flashes per grid cell accumulated during the corresponding five-minute input interval; this is a reconstruction of concurrent lightning activity, not a forecast. Use the fixed categorical FED scale with class boundaries 0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, and >256 flashes per cell. Black represents valid zero lightning; dark blue through cyan represents low FED; green, yellow, orange, and red represent progressively higher FED; magenta and near-white represent the highest FED classes. Gray marks invalid ABI cells and is not a FED value. Preserve the exact spatial alignment, temporal order, valid zero-lightning regions, and invalid-cell mask throughout the video.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Reconstruct concurrent lightning flash-extent density on the same grid and timeline as an infrared cloud video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Reconstruct graded lightning-extent density video from infrared cloud video on the same grid and timeline.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The GOES-16 pipeline combines ABI Band 13 radiances with GLM observations. It accumulates footprint-weighted flashes for each five-minute interval and renders the fixed categorical density scale; this task reconstructs simultaneous observations.

1. Source identity and selection: [src/pipeline/config.py](src/pipeline/config.py).
2. Sample assembly and validation: [scripts/generate.py](scripts/generate.py).

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_477
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

The complete source package includes resources outside Git: `verification/full_census.csv`. Restore them through the [source-resource guide](../../../../docs/source-resources.md).

Install the dependencies declared in [requirements.lock.txt](requirements.lock.txt), [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate.py --help
```

The following options are declared by this source entry; supply real paths and choose a scope before running it:

| Option | Meaning from the interface |
| --- | --- |
| [`--selection`](scripts/generate.py#L37) | Optional; prepared source/index selection |
| [`--raw-root`](scripts/generate.py#L42) | Optional; source location or input identity |
| [`--output-root`](scripts/generate.py#L43) | Optional; local destination |
| [`--num-samples`](scripts/generate.py#L46) | Optional; limit selected samples |
| [`--stage`](scripts/generate.py#L48) | Optional; choices: ['local', 'validation', 'full'] |
| [`--audit-output`](scripts/generate.py#L52) | Optional; local destination |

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
| `FPS` | 1.0 | [src/pipeline/config.py](src/pipeline/config.py#L21) |
| `FRAMES` | 12 | [src/pipeline/config.py](src/pipeline/config.py#L22) |

Metadata binds the task and sample to their source and producing implementation. Inspect the linked configuration and writer before changing media settings; a constant in an original task is not a universal toolkit default.

## Verification and provenance

The retained release validation records an entry check for this task. This does not establish a fresh regeneration of the complete source
collection. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
