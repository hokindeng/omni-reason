# Reference-guided video colorization

**“Recover a full-color video from a grayscale clip using its first color frame as the reference.”**

## Basic information

| Field | Value |
| --- | --- |
| Task | `rv2v:Task_698` |
| Capability | Visual Restoration & Completion (`R`) |
| Sub-capability | Photometric & Color Correction (`R4`) |
| Observed scene domains | Nature and Earth observation (`ENV`); Human activities and interaction (`HUM`); Object-centric and product scenes (`OBJ`) |
| Source terms | [Sources and licenses](../../../../data/sources.md#rv2v-task-698) |
| Benchmark set | Main; included in Mini |
| Model inputs | Grayscale video, first-frame RGB image and instruction |
| Data source | OpenVid-1M |
| This implementation | `1.0.0`; native resolution, frame rate and frame count |
| Final data inventory | 898,556 samples; see the [task catalog](../../../../data/tasks.md) |

## Example

Actual Mini sample: `Task_698_reference_guided_video_colorization_000433919`.

> Colorize the entire grayscale video using the provided RGB image of its first frame as the color reference. Keep the colors of people, objects, and the scene consistent with the reference and stable over time. Preserve all motion, camera movement, structure, frame timing, and resolution. Return the complete color video.

The grayscale input preserves motion and structure; the RGB reference provides
first-frame colors, and the dataset target supplies the full color video.
Obtain the selected media through the [source-aware access process](../../../../docs/access.md).

## Task definition

Use the reference to infer the colors of the continuing scene, while preserving the input's objects, motion, geometry and timing. Colors should remain coherent across frames. The complete target video is withheld from the model; only its first-frame color reference is provided. The construction metadata records frame 1 as the start of colorization evaluation, after the supplied reference frame.

<!-- task-core:start -->
## GPT-as-Judge

**Task Core:** Colorize the entire grayscale video from the first-frame color reference while maintaining temporal color consistency.

The Judge assesses this Core against the sample instruction and inputs. [Judging standard](../../../../benchmark/judge/README.md).
<!-- task-core:end -->

## How the pipeline works

The implementation is in [src/pipeline.py](src/pipeline.py); [scripts/generate.py](scripts/generate.py) handles manifest selection and source retrieval.

1. Download a source object by its pinned S3 version and verify its byte count and SHA-256.
2. Admit constant-frame-rate, 8-bit SDR `yuv420p` video lasting at least two seconds.
3. Retain source luminance and neutralize chroma (`U=V=128`) to produce the grayscale input. Decode the first source frame to an RGB PNG reference.
4. Preserve compatible H.264 target bytes; otherwise encode a browser-compatible target. Input encoding uses H.264 High, CRF 18, with an 8 Mb/s bound.
5. Check full frame timing, dimensions, frame count, neutral input chroma and exact reference RGB. Encoding must meet PSNR ≥ 35 dB and SSIM ≥ 0.95 against the appropriate source representation.
6. Write sample identities and quality measurements. Existing outputs are reused only after their source and payload hashes match.

## Use this task

**Use existing data.** Follow the [Data guide](../../../../data/README.md) or [Benchmark guide](../../../../benchmark/README.md). After downloading Mini, run from the repository root:

```bash
python3 toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_698
```

**Study or run the original pipeline.** Use the [workspace exporter](../../configuration/README.md) to obtain an independent checkout. This task needs no production-location substitution. Install [requirements.txt](requirements.txt) and FFmpeg/ffprobe with libx264; the implementation uses Python's `hashlib.file_digest`, requiring Python 3.11 or later.

Supply the original ordered JSONL manifest and authorized reads of its S3 object versions. Each row needs `index`, `video`, `split`, `upstream_revision`, `bucket`, `key`, `version_id`, `sha256` and `size`. The manifest and original video payloads are separate inputs, not bundled with this source directory.

From the exported task directory, with `TASK_EXPORT_COMMIT` set to that new checkout's actual Git HEAD:

```bash
TASK_EXPORT_COMMIT="$(git rev-parse HEAD)"
python scripts/generate.py --manifest /path/to/source-manifest.jsonl \
  --output /path/to/new-output --cache /path/to/source-cache \
  --commit "$TASK_EXPORT_COMMIT" --limit 5 --workers 1 --io-workers 2 \
  --report /path/to/new-report.jsonl
```

This invocation writes local outputs and a new report; it does not enable S3 publication. For a new colorization task without the original manifest, adapt the [template workflow](../../../templates/README.md).

## Output and configuration

```text
Task_698_reference_guided_video_colorization_<index>/
  input_video.mp4
  target_video.mp4
  prompt.txt
  metadata.json
  reference/first_frame.png
```

Metadata includes source version/hash, native media properties, target-copy versus re-encoding status, compression checks and payload hashes. `--shard-index`/`--shard-count` partition the original index order; `--limit` bounds samples within the selected shard. `--preset` accepts `ultrafast`, `veryfast` or `fast`. Quality thresholds and native timing remain enforced.

## Verification and provenance

[tests/test_pipeline.py](tests/test_pipeline.py) covers deterministic sharding, fixture-media generation, repeatability, resume conflicts, compatible target copies and incompatible-codec conversion. See [validation scope](../../../../docs/acceptance.md).

Upstream code identity is recorded in the [task registry](../../registry.json). The standalone export records its own file hashes and Git identity.
