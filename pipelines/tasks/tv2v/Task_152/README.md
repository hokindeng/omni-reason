# Instruction-guided video object removal

**“Remove the object named in an instruction and fill the exposed background consistently across the video.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_152` |
| Capability | Content & Appearance Editing (`E`) |
| Sub-capability | Object, Background & Canvas Editing (`E1`) |
| Observed scene domains | Built and spatial environments (`BUI`); Sports and exercise (`SPT`); Arts and animation content (`ART`); Human activities and interaction (`HUM`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-152) |
| Benchmark set | Main; included in Mini |
| Model inputs | Video and instruction |
| Data source | ReCo-Data, removal pairs |
| This implementation | `0.2.0`; 832 × 480, 16 FPS, 81 frames per video |
| Final data inventory | 121,541 samples; see the [task catalog](../../../../data/tasks.md) |

## Example

Actual Mini sample: `Task_152_instruction_guided_video_object_removal_000104784`.

> Remove the laptop with the Apple logo.

The input contains the named laptop; the paired dataset target removes it
and fills the exposed background. This target is supervision, not a model answer.
Obtain the selected media through the [source-aware access process](../../../../docs/access.md).

## Task definition

The requested object should disappear throughout the clip, with a plausible background where it was visible. Unrequested content, scene geometry and motion should remain consistent. The prompt must identify the requested edit from the input alone; the target is not supplied to the model.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Remove the instructed object or pattern from the video and continuously complete the removed region.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

1. Load the fixed ReCo removal configuration and the versioned archive-member inventory. [Configuration](src/pipeline/config.py) and [inventory loader](src/pipeline/inventory.py) define the expected source identity.
2. Match each source video to its publisher-provided removal target. [Candidate selection](src/pipeline/pipeline.py) checks paths, matching basenames and duplicate triples.
3. Normalize instruction wrappers, exclude rows outside the removal contract, and apply four explicitly recorded prompt clarifications. The [prompt policy](src/pipeline/prompt_policy.py) verifies the [clarification file](verification/prompt_clarifications.json) by SHA-256 before applying it.
4. Read the selected archive members through [versioned S3 range access](src/pipeline/s3_source.py), preserve the paired video bytes, and write the prompt and source metadata.
5. [Validate and publish each sample](src/pipeline/sample_io.py) with media checks, content identities and create-only output behavior.

The implementation admits 121,541 rows from 121,672 source configuration rows. This is paired-data assembly; it does not run an object-removal model to synthesize new targets.

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final downloads, or the [Benchmark guide](../../../../benchmark/README.md) for Mini/Main. After downloading Mini, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_152
```

**Study or run the original pipeline.** First restore the inventory listed in [source resources](../../../../docs/source-resources.md): `verification/source_inventory.json.gz` is outside the Git checkout. Export an independent task workspace using the [configuration guide](../../configuration/README.md), supplying `__OMNI_TV2V_BUCKET__` for your authorized source location. You also need access to the exact source configuration and archive versions referenced by that inventory.

Install [requirements.txt](requirements.txt) in an isolated Python environment and provide FFmpeg/ffprobe. From the exported task directory, a bounded local-output invocation is:

```bash
python scripts/generate.py --inventory /path/to/source_inventory.json.gz \
  --output-root /path/to/new-output --stage local --num-samples 5 --workers 1
```

Replace the paths with real prepared resources. This command still reads the original S3 source. Local mode writes samples without publishing them to S3. The source's production stages retain their original infrastructure assumptions; use the [template tutorial](../../../templates/README.md) to build a new task from your own material.

## Output and configuration

```text
Task_152_instruction_guided_video_object_removal_<index>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
```

Metadata records source configuration identity, archive/member identity, hashes and prompt transformations. `--sample-indices` selects explicit zero-based eligible indices instead of `--num-samples`. `--workers` accepts 1–32. Output resolution, frame count and source census are fixed contracts, not general resizing options.

## Verification and provenance

[The local self-check](scripts/self_check.py) covers metadata, prompt policy and sample I/O using fixtures. The release's recorded checks include the entry and the actual prompt-policy loader/application; they do not establish regeneration of all ReCo samples. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.
