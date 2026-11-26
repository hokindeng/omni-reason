# Stereo RGB to metric depth video

**“Recover left-view metric depth from synchronized stereo RGB video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_538` |
| Capability | Spatial Structure & Geometry (`G`) |
| Sub-capability | Depth, Disparity & Range Structure (`G1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Transportation and mobility (`TRN`); Nature and Earth observation (`ENV`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-538) |
| Benchmark set | Transfer |
| Model inputs | Video and instruction |
| Data source | TartanAir V2: synchronized left/right RGB and metric depth |
| Final data inventory | 14,826 samples; [collection scope](../../../../data/tasks.md) |
| Source entry | [scripts/generate_full.py](scripts/generate_full.py) |

## Example

Instruction defined in [the source](src/pipeline/config.py#L11):

> Convert this synchronized stereo RGB video into a dense metric-depth video for the left-camera view. Use the stereo calibration and baseline supplied with the input to recover absolute depth in metres from stereo disparity; do not output relative depth. Preserve temporal alignment, frame count, frame order, and timing. Render valid left-view depth with one fixed, monotonic depth-to-color mapping that remains consistent across the entire clip, so nearer and farther depths remain visually distinguishable. Render invalid or non-positive depth as black.

For an actual released example, follow the download/read path below. Input is the model condition; the data Target is supervision and evaluation material. It is not a model-generated showcase result.

## Task definition

Recover left-view metric depth from synchronized stereo RGB video. The instruction and Input together define the requested result.
The task uses no separate Reference media. Target is available for supervision and
evaluation, and is not supplied as a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use stereo video to generate left-view-aligned dense depth video with clear distance ordering and stable colors.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The stereo source census and depth census determine paired candidates. The renderer creates the stereo Input layout and a left-aligned Target with the fixed metric-depth color mapping.

1. Bind the complete source census, depth-validity census and exact raw manifest; verify source bytes before generation.
2. Use [the renderer](src/pipeline/render.py) to place left/right RGB side by side and map left-view metric depth to the fixed color scale.
3. [Generate](scripts/generate_full.py) aligned videos, instruction and metadata; matching completed outputs can be reused.
4. [Audit the outputs](scripts/audit_full.py) against their source census and producing code identity.

## Use this task

**Use existing data.** Select this task in the [Data guide](../../../../data/README.md),
or use its Transfer samples from the [Benchmark guide](../../../../benchmark/README.md).
After downloading the relevant benchmark, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_538
```

**Study or run the original pipeline.** Export a separate task workspace using
the [configuration guide](../../configuration/README.md). Prepare the original source media, annotations and inventories expected by the entry before generation. A sample-count limit does not replace these source prerequisites.

Consult the [source-resource guide](../../../../docs/source-resources.md) for the distinction between code, input inventories and source media.

Install the dependencies declared in [requirements.txt](requirements.txt). From the exported task directory, inspect the actual command interface:

```bash
python scripts/generate_full.py --help
```

Supply the prepared inputs explicitly:

```bash
python scripts/generate_full.py --raw-root /path/to/raw \
  --source-census /path/to/source-census.json \
  --depth-census /path/to/depth-census.json \
  --raw-manifest /path/to/raw-manifest.json \
  --output /path/to/depth-samples --run-id '64-character-hex-run-id'
```

Use the same run identity and inputs to resume. The default code identity comes
from the exported checkout. This entry generates the admitted census; it does
not provide a sample-limit option or acquire the raw data.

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
Task checks are available in [eval/test_contract.py](eval/test_contract.py), [eval/test_depth_scan.py](eval/test_depth_scan.py), [eval/test_full_resume.py](eval/test_full_resume.py).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Retain [design/2026-09-16_gate-a-census/license-resolution.json](design/2026-09-16_gate-a-census/license-resolution.json). Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
