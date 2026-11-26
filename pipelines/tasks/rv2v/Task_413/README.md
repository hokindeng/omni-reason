# External to eye in hand video translation

**“Translate an external robot view into a synchronized eye-in-hand view using an initial image reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_413` |
| Capability | View Synthesis & Transformation (`V`) |
| Sub-capability | Cross-Camera & Projection Conversion (`V2`) |
| Observed scene domains | Robotics and embodied agents (`ROB`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-413) |
| Benchmark set | Main; included in Mini |
| Model inputs | Input video, instruction and task-specific Reference assets |
| Source | Arthur12137/SoftVTBench |
| Final data inventory | 4,213 samples; [task catalog](../../../../data/tasks.md) |

## Example

A representative instruction, paraphrased from the task definition:

> Translate an external robot view into a synchronized eye-in-hand view using an initial image reference.

The task's prompt construction is available in the implementation links below. This paraphrase is not a quoted dataset prompt.

To inspect the task on an actual released sample, download the Mini set using the [Benchmark guide](../../../../benchmark/README.md), then run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_413
```

## Task definition

Preserve the manipulation and native camera geometry; the model input does not contain force or state overlays. The reference's role is part of the task contract; preserve its declared identity and temporal relationship. The target is supervision and evaluation material and is not supplied as an additional model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Use the first-frame reference as an anchor to convert external robot-arm manipulation video into a synchronized wrist-mounted eye-in-hand camera view.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The SoftVTBench loader resolves publisher manifests to a pinned local snapshot. Geometry uses native dimensions, boundary selection fixes windows, and deterministic decoding/encoding constructs synchronized views and references.

| Implementation | What to inspect |
| --- | --- |
| [src/pipeline/source.py](src/pipeline/source.py) | Resolve publisher manifests to the pinned local snapshot. — `EpisodeSource`, `iter_sources`, `episode_key`, `suffix` |
| [core/sample.py](core/sample.py) | Create-only commit, payload integrity and logical fingerprint. — `fingerprint`, `verify_existing`, `commit_sample` |
| [src/pipeline/geometry.py](src/pipeline/geometry.py) | Native geometry of the pinned publisher release, never a resize policy. — `native_size` |
| [src/pipeline/media.py](src/pipeline/media.py) | Deterministic publisher video decode and create-only H.264 encode. — `decode_window`, `encode_h264_create_only`, `count_video` |
| [src/pipeline/config.py](src/pipeline/config.py) | Frozen view-transfer contract; no force/state overlay is a model input. |

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) for selective Final samples or the [Benchmark guide](../../../../benchmark/README.md) for the fixed evaluation set.

**Run or adapt the implementation.** Export a separate task workspace using the [configuration guide](../../configuration/README.md) with `--task rv2v:Task_413`. Check [optional source resources](../../../../docs/source-resources.md) for input inventories stored outside Git.

Use an isolated environment with [requirements.txt](requirements.txt) and the media tools required by the source. Original raw data, source/selection manifests and any task-specific model assets remain separate prerequisites. The entry is [scripts/generate.py](scripts/generate.py); from the exported task directory, inspect its options with:

```bash
python scripts/generate.py --help
```

| Entry option | Role |
| --- | --- |
| `--commit` (required) | Actual producing checkout identity |
| `--inventory-uri` (required) | Task-specific source/selection identity file |
| `--inventory-version` (required) | Task-specific source/selection identity file |
| `--` (required) | See the argument declaration for its exact accepted value |
| `--limit` | Bounded selection; source preflight may still inspect more inputs |

A sample-count option limits emitted samples, not necessarily source verification. Use local output paths; publishing generated data is a separate action. To create a new task from your own material, use the supported [template tutorial](../../../templates/README.md).

## Output and configuration

The released sample interface is:

```text
<sample_id>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
  reference/            Task-specific conditioning assets
```

Reference paths declared by this source: `reference/output_example_first_frame.png`.

Media constants declared by this source: `FRAME_COUNT: 81`, `FPS: 20`. Individual source adapters and validation may impose additional constraints.

Read `metadata.json` for source identity, media properties and the exact reference inventory. The Final catalog count describes the current dataset inventory; it does not by itself prove that every sample was produced by this retained source version.

## Verification and provenance

Included checks: [tests/test_contract.py](tests/test_contract.py). Their scope includes explicit manifest paths with repeated task directory; native publisher geometry. These checks cover the listed behavior; complete production regeneration requires the original inputs.

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.

Existing source and component terms remain applicable; see [component licenses](../../../../docs/licenses.md).
