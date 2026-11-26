# Rolling-shutter correction

**“Convert rolling-shutter video to its time-aligned global-shutter view while
preserving scene content, framing, appearance and motion.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `tv2v:Task_119` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Imaging Geometry Correction (`R2`) |
| Observed scene domains | Transportation and mobility (`TRN`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#tv2v-task-119) |
| Benchmark set | Transfer |
| Model inputs | Rolling-shutter video and instruction |
| Sources | Carla-RS and BS-RSC paired rolling/global-shutter frames |
| Released Data | 1,831 samples; [task catalog](../../../../data/tasks.md) |

One implementation supports two modes:

| Mode | Output units | Media | Candidate indices |
| --- | --- | --- | --- |
| `scenes` (default) | 250 Carla-RS + 81 BS-RSC scenes | Carla: 10 frames, 640 × 448, 20 FPS; BS-RSC: 50 frames, 1024 × 768, 25 FPS | 1–331 |
| `carla-windows` | Six five-frame windows per Carla scene; 1,500 total | 640 × 448, 20 FPS; stride one | 0–1499 |

Use separate output directories for the two modes. The released collection
contains both whole-scene and window samples. A new run has its own code
identity and does not replace the released data.

## Example

The instruction in [config.py](src/pipeline/config.py) is:

> Correct the rolling-shutter distortion and produce the time-aligned global-shutter video while preserving scene content, framing, appearance, and motion.

Each Input frame pairs with the global-shutter Target at the same source index.
A window uses exactly the same five frame IDs for Input and Target.

To inspect a released sample, download Task 119 through the
[Benchmark guide](../../../../benchmark/README.md), then run:

```bash
python3 toolkit/run.py read-sample work/benchmark-transfer --task tv2v:Task_119
```

## Task definition

Correct acquisition-induced geometric distortions against the aligned
global-shutter target. No reference asset is supplied. Target is supervision
and evaluation material, not a model input.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Correct rolling-shutter distortion to recover global-shutter video aligned with the original timeline.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

1. [Discover paired scenes](src/pipeline/sources.py) from ZIP files or extracted
   PNGs, enforce complete frame pairing and order scenes deterministically.
2. [Preflight sources](src/pipeline/pipeline.py). Carla has 251 structural scenes;
   one fixed corrupt input in `train/Carla_town01/seq_27` excludes that scene,
   leaving 250. Other decoding failures are rejected.
3. Keep complete scenes, or enumerate five-frame Carla windows with stride one.
   Apply candidate indices or sample limits after preflight.
4. [Encode aligned H.264 videos](src/pipeline/video.py), decode every frame and
   require at least 30 dB round-trip PSNR against the source PNGs.
5. Write the instruction and metadata; validate the sample. Matching completed
   samples are checked and reused, while conflicting outputs are rejected.

## Use this task

Export with the [workspace guide](../../README.md), supplying
`__OMNI_TV2V_BUCKET__`. Inside the exported directory, install
[requirements.txt](requirements.txt) and FFmpeg/ffprobe.

`scenes` requires `carla_rs_train.zip`, `carla_rs_test.zip` and `BS-RSC.zip`,
or equivalent extracted layouts. Window mode needs complete Carla sources.
**`--num-samples 5` limits output, not source preparation.**

```bash
python scripts/generate.py --dataset-root /path/to/complete-source \
  --output-root /path/to/scenes --num-samples 5

python scripts/generate.py --mode carla-windows \
  --dataset-root /path/to/complete-carla-source \
  --output-root /path/to/windows --num-samples 5
```

`--candidate-indices` selects global indices instead of `--num-samples`;
`--source-filter` narrows dataset/split/scene identifiers. For arbitrary new
sources or admission rules, use [templates](../../../templates/README.md).

## Output and configuration

```text
Task_119_rolling_shutter_correction_<index>/
├── input_video.mp4
├── target_video.mp4
├── prompt.txt
└── metadata.json
```

Metadata records dataset, split, scene/window, media properties and fingerprint.
Scene IDs start at one; window IDs start at zero. Their outputs stay separate.

## Verification and provenance

[Source tests](tests/test_bsrsc_source_delta.py) check BS-RSC pairing and Carla
identity compatibility. [Window tests](tests/test_windows.py) check aligned
windows, 1,500 unique identities, index bases and metadata.

The [registry](../../registry.json) records upstream method sources used in this
consolidated implementation. New exports record their own hashes and Git
identity. Complete production regeneration requires the original inputs.
Source/component terms remain in [component licenses](../../../../docs/licenses.md).
