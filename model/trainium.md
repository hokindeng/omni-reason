# Run Omni-Reason-1 on Trainium

**“Run the released model on Trainium2 with your video, instruction and optional references.”**
This guide uses the released component model and the same input options as the
[CUDA runner](cuda.md). Trainium and CUDA have
separate environments. Training exports run on both; see
[Use a model you trained](#use-a-model-you-trained).

[Model overview and example](README.md) · [Performance choices](performance.md)

## Prepare a dedicated host

Use a Linux Trainium2 host with the Neuron driver and Docker. One
`trn2.3xlarge` provides the single-chip configuration: 96 GiB device memory and
124 GiB usable host memory in our measured host. Allow at least 150 GB free disk
for the 56.04 GB components, container, compilation cache and results. The
included examples generate 25/49/97 frames at 256 × 448; other shapes may need
more memory and compilation. Obtain access to the fixed model on HF or its S3
mirror before downloading it.

Run from the [repository root](../docs/getting-started.md#get-the-code):

```bash
docker build -f model/Dockerfile.neuron -t omni-reason-neuron:1.0.0 .
mkdir -p "$PWD/work/trainium"
bash model/neuron.sh "$PWD/work/trainium" 0 --doctor
```

The Dockerfile pins the tested Neuron runtime, compiler and PyTorch dependencies.
The host must supply a compatible Neuron driver; the container does not install
or change the host driver. `--doctor` checks runtime availability without loading
weights. Parallel execution and weight-loading helpers are included in the
model package; no training package or Platform repository is required.

## Generate the robot example

```bash
bash model/neuron.sh "$PWD/work/trainium" 0 \
  --example robot --output /work/robot-output
```

Missing model and example files are downloaded from pinned HF revisions and
verified by size and SHA-256. If HF requires authentication, use a protected HF
token file through your normal container credential mechanism, or prepare
`work/trainium/model-assets` with the [S3 mirror](README.md#use-the-s3-mirror).
Do not put tokens in source files or command-line arguments. The wrapper's
`OMNI_NEURON_HF_TOKEN_FILE` accepts an absolute, private token-file path and mounts
it read-only; authentication is optional when the model is publicly accessible.

The command writes `sample_000.mp4`, `inference-config.json` and
`inference-receipt.json` under `work/trainium/robot-output`. The `runtime/`
subdirectory retains stage logs, prepared inputs and rank/output identities.
Choose a new output directory for each run. Add `--offline` to use only existing
verified assets. Initial model loading and first-shape compilation add startup
time; the compiler cache remains under `work/trainium/neuron-cache`.

Defaults are 25 frames, 24 fps, 256 × 448 (height × width), 50 steps, CFG 1.5 and
seed 42. The input is resampled, cropped to the requested initial temporal window
and resized by the shared preprocessing path. A longer source is not processed
in full automatically. Play the answer and inspect the
robot highlight, scene details and motion.

## Reference and custom inputs

```bash
bash model/neuron.sh "$PWD/work/trainium" 0 \
  --example colorization --frames 49 --output /work/colorization-output

# Place your inputs inside work/trainium so the container can read them.
bash model/neuron.sh "$PWD/work/trainium" 0 \
  --source /work/input.mp4 --ref /work/reference.png \
  --prompt "Your task instruction" --frames 97 --output /work/custom-output
```

Use `--prompt-file /work/instruction.txt` for a long instruction. Repeat `--source`
or `--ref` for multiple conditions. Supported frame counts are 8n+1. The public
release weights and sampling settings are shared with CUDA; numerical backend
differences can produce different pixels.

## Use a model you trained

The [Trainium training workflow](../training/README.md) exports a component model. Copy the
complete export directory into the work directory and select it with `--checkpoint`, keeping the
same input and generation options:

```bash
bash model/neuron.sh "$PWD/work/trainium" 0 --checkpoint /work/exports/my-model \
  --source /work/input.mp4 --prompt "Your task instruction" --output /work/my-trained-answer
```

The engine verifies the export against its `export.json` receipt and requires its frozen
components (VAE, text encoder, connectors, scheduler) to match the published model. It does
not replace your trained transformer with the published weights.

## Select input and reference windows

The instruction describes editing, restoration or future prediction. Choose the
observed window and answer length independently when your task needs it:

```bash
bash model/neuron.sh "$PWD/work/trainium" 0 \
  --source /work/input.mp4 --source-start 24 --source-frames 25 \
  --frames 49 --prompt "Predict the next movement from this observation." \
  --output /work/prediction-output
```

This observes 25 frames starting one second into the input and generates 49
frames. `--source-start` and `--reference-start` are integer indices on a 24-fps
timeline, not seconds. Frame counts are `8n+1`. Add `--ref /work/reference.mp4
--reference-start 48 --reference-frames 25` to select a separate video-reference
window beginning at two seconds. A static reference image retains one frame.
Omitting source/reference lengths preserves the original `--frames` behavior.

At 256 × 448, input, reference and output share a 3,696-token budget: 97 input
frames, 97 output frames and 49 video-reference frames fill it. Reduce one window
if the combination is too large. `--dry-run` and `Engine.run` reject an
over-budget request before any model loads, and a rejected request leaves a
running engine available for the next one. The Python Engine accepts the same four window
fields with underscores. Eight single-chip full-model tests cover distinct
lengths and offsets, image/video references, the full budget and repeat requests;
default latent values and decoded pixels match the legacy request exactly.

## Assign chips explicitly

| Chip IDs | TP | CFG branches | CP | Use |
| --- | ---: | ---: | ---: | --- |
| `0` | 4 | sequential | 1 | Single-chip first run |
| `0,1` | 4 | parallel, 2 | 1 | Faster serving worker |
| `0,1,2,3` | 4 | parallel, 2 | 2 | Advanced sequence partitioning |
| `0,1,2,3,4,5,6,7` | 4 | parallel, 2 | 4 | Advanced sequence partitioning |
| `0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15` | 4 | parallel, 2 | 8 | Advanced sequence partitioning |

These are physical chips, each with four logical ranks under LNC2. A
`trn2.3xlarge` supports only the first row. Multi-chip layouts require a suitable
single host with enough chips; separate single-chip instances do not form one CP
worker. Use only chips assigned to you. For example:

```bash
bash model/neuron.sh "$PWD/work/trainium" 0,1 \
  --example robot --frames 97 --output /work/two-chip-output

bash model/neuron.sh "$PWD/work/trainium" 0,1,2,3 --advanced-cp \
  --example robot --frames 97 --output /work/four-chip-output
```

Four or more chips require `--advanced-cp`. In the paired E.2 study, two chips
preserved all sixteen tested baseline outputs exactly. CP layouts reduced
single-request latency further and introduced output differences, including
visible geometry changes in a view-translation example. Inspect the
[paired fidelity results](../experiments/setup/hardware-scaling/README.md) when
choosing a configuration. GPU `--optimization` modes are independent options and
do not select Trainium layouts.

For concurrent workers, assign disjoint aligned chip ranges, separate work/state
directories and one shared host lock directory. The wrapper shares
`/tmp/omni-neuron-<uid>` by default; a duplicate allocation fails before loading
weights. These are cooperative locks, not an isolation boundary for untrusted
users. All processes sharing a chip pool must use the same lock directory.

## Keep the model loaded

For a queue worker, use the installed Python engine in the Neuron environment:

```python
from omni_reason.neuron.engine import Engine

with Engine("/work/model-assets", "/work/worker", chips="0,1") as engine:
    result = engine.run({
        "prompt": "Your task instruction", "sources": ["/work/input.mp4"],
        "references": [], "frames": 25, "height": 256, "width": 448,
        "fps": 24, "seed": 42, "steps": 50, "cfg": 1.5,
    })
    print(result["result"], result["receipt"])
```

One engine handles one request at a time and retains the sampler, CPU encoders,
decoder and up to four instruction encodings. Each request encodes its own media.
Create separate engines on disjoint chips for parallel requests. CPU encoding,
decoding, loading and queue wait are separate from the accelerator sampling
seconds in the receipt. `--decode-threads` defaults to six. Full processing time
is recorded in the engine receipt. Close the engine when the worker stops.
Waits are bounded in seconds by `OMNI_NEURON_START_TIMEOUT` (sampler startup,
default 3600), `OMNI_NEURON_CONDITION_TIMEOUT` (CPU encoder startup and each
request's conditioning, default 900) and `OMNI_NEURON_REQUEST_TIMEOUT` (each
request's sampling and decoding, default 3600).

The sampler exchanges lightweight heartbeats while idle; these do not generate
video or change request numbers. A queue worker should call `engine.check_health()`
before accepting a job. It checks that the sampler and CPU conditioning processes
are alive and raises with their log paths if either has exited. Close a failed
engine and start a fresh one before accepting another job.

## Inspect failures

Logs remain under the output's `runtime/session-*/` directory. Check
`sampler.log` for device/compilation errors and `conditioning.log` for CPU
encoding errors. A missing runtime is reported before any download. An assigned
chip that is unavailable or already leased fails startup. Preserve the failed
output and choose a new output directory for a retry. The [installation record](../tools/release/metadata/2026-11-17-model-backends.json)
binds the tested environments and input-to-video outputs.
