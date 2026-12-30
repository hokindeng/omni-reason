# Omni-Reason-1

**“Provide a video, an instruction and optional references; get a video answer on your own hardware.”**

Omni-Reason-1 is a **13B video-to-video model**. Download its complete components
from [Hugging Face](https://huggingface.co/Omni-Reason/Omni-Reason-1).
Both Trainium and CUDA use the same released components and example inputs.
Choose one environment below; no Data or Benchmark download is needed.

To use the model on Platform instead, install the [`omni-reason` command](../docs/cli.md);
its `tv2v` and `rv2v` commands need no local hardware.

## Choose how to run

| Your setup | Start here | First result |
| --- | --- | --- |
| Trainium2 host with Neuron driver and Docker | [Trainium tutorial](trainium.md) | A generated MP4, its input/settings record and an execution receipt |
| NVIDIA GPU, at least 48 GB VRAM and 64 GiB host RAM for the examples | [CUDA tutorial](cuda.md) | A generated MP4 and its input/settings record |
| Browser, without your own accelerator | [Platform preview](#platform-preview) | Generate and download videos after registration |

The Trainium wrapper selects `--backend trainium` explicitly. Run directly,
`python model/run.py` selects Trainium on a host with Neuron devices and CUDA
elsewhere; pass `--backend` to choose yourself.
Trainium names the hardware; Neuron is its runtime, not a separate model.

## Platform preview

**[Omni-Reason Platform](https://platform.omni-reason.com/).**
The hosted service is free and for research use only.
[Create an account ↗](https://platform.omni-reason.com/register) with your email address.
Upload a video, enter an instruction and optionally add a reference; submit,
follow the queue, then preview and download the generated video.

Web, API and CLI share your account and private Gallery. The public
[API and CLI guide](https://platform.omni-reason.com/api) covers authentication,
submission and download commands. Access and usage are subject to available
research capacity. For self-hosting, use the independent Trainium or CUDA
workflow under the model's component licenses.

To try the hosted model from a terminal, install the `omni-reason` package using Python 3.11
or newer:

```bash
python -m pip install omni-reason
omni-reason login
```

Approve the login in your browser. The client needs no local accelerator, model
weights or PyTorch; it installs from PyPI. Use `omni-reason doctor --frames 25`
to check availability without submitting a task. Then use your own video:

```bash
omni-reason tv2v "Your task instruction" --input input.mp4 --output answer.mp4
```

For a task with a reference image or video, use `rv2v`:

```bash
omni-reason rv2v "Colorize the video using the reference image." \
  --input grayscale.mp4 --reference reference.png --output colorized-answer.mp4
```

Both commands use the same model. `rv2v` requires `--reference`; existing
`tv2v --reference` commands continue to work. The [terminal guide](../docs/cli.md#generate-a-video-on-platform)
explains both input forms and how to resume a request. API examples and timing
options are in the Platform developer guide.

## See the example

Try a real task: **highlight the visible robot in green while preserving the
surrounding scene and motion.** This Mini example, `tv2v:Task_264`, uses its
complete instruction. The model receives Input; Target is for comparison only.

<!-- media:robot-highlight:start -->
<a href="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/robot-highlight.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/robot-highlight-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/robot-highlight-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/robot-highlight-dark.webp"><img src="../assets/showcase/robot-highlight-light.webp" alt="Follow the visible robot" width="100%"></picture></a>

[Media credits](../assets/CREDITS.md)

<!-- media:robot-highlight:end -->

The recorded example lasts 6.6 seconds. Both first-run tutorials generate a
shorter window: 25 frames at 24 fps, about one second.
[View the CUDA tutorial output](../assets/showcase/runtime-robot.mp4).
A longer input is resampled and cropped to the requested window; generation
does not automatically process its full duration.

## Try the reference example

Use `--example colorization` after the first run. It colorizes grayscale
*Big Buck Bunny* footage using an independent RGB reference frame.
This licensed-film demonstration is separate from the Benchmark.

<!-- media:runtime-colorization:start -->
<a href="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/runtime-colorization.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/runtime-colorization-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/runtime-colorization-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/runtime-colorization-dark.webp"><img src="../assets/showcase/runtime-colorization-light.webp" alt="Try reference-guided colorization" width="100%"></picture></a>

[Media credits](../assets/CREDITS.md)

<!-- media:runtime-colorization:end -->

A completed command confirms that the model runs. Inspect the answer for task
correctness, scene detail and motion. [Paper results](../experiments/README.md) describe
the fixed evaluation; [Benchmark](../benchmark/README.md) evaluates your own outputs.

## Continue with your own work

- **Own videos and references:** follow the custom-input step in your hardware tutorial.
- **Repeated requests:** use the [Trainium Engine](trainium.md#keep-the-model-loaded)
  or the [CUDA Python pipeline](cuda.md#run-multiple-videos).
- **Faster execution:** consult [performance choices](performance.md) after the first run.
- **Your trained model:** [train and export](../training/README.md), then
  run the export on [Trainium](trainium.md#use-a-model-you-trained) or
  [CUDA](cuda.md#use-a-model-you-trained).

You can train, export and generate on one Trainium host. The supported
fine-tuning workflow trains on Trainium and exports model components that both
inference backends load. This release does not supply GPU training. Both loaders
verify a training export against its `export.json` receipt and require its
frozen components to match the published model.

## Select independent media windows

For custom inputs on either backend, `--frames` controls the answer,
`--source-frames` controls the observed video, and `--reference-frames`
controls a video reference. Each frame count is `8n+1`; images retain one frame.
`--source-start` and `--reference-start` are integer indices on the 24-fps
timeline (24 means one second). Omitted lengths follow `--frames`, preserving
the original first-run example settings.

For example, add `--source-frames 25 --frames 49 --source-start 24` to a
custom-input command to condition a 49-frame answer on 25 observed frames
starting one second into the input. Describe the task, including any future
prediction, in the instruction. These arguments select media windows; they
do not classify or rewrite the task.

The CUDA Python API accepts the same four names with underscores; Trainium
Engine cases accept `source_frames`, `reference_frames`, `source_start`
and `reference_start`. The packed input, reference and answer must fit the
model's token buckets. At 256 × 448, each temporal latent frame occupies 112
tokens; the largest bucket is 3,696 tokens. If no reference is supplied, the
NULL reference occupies 112 tokens. Short source videos repeat their final
frame when the requested window extends beyond the available footage.
The hosted Platform validates bounded selections and reports their exact
timing before generation.

See the concrete window-selection examples in the [Trainium guide](trainium.md#select-input-and-reference-windows)
and [CUDA guide](cuda.md#select-input-and-reference-windows). The new window
controls have been exercised in eight full-model single-chip Trainium requests;
CUDA has shared conditioning and API tests, with no new GPU hardware run for
this addition. Existing backend acceptance remains recorded separately.

## Model size and downloads

| Item | Value |
| --- | --- |
| Generation transformer | **13B** — 13,124,889,728 parameters (approximately 13.125 billion) |
| Released precision | bfloat16 |
| Complete runtime download | **56.04 GB** — 56,040,245,137 bytes across 27 files |

The 13B label counts the generation transformer. Fine-tuning updates these
parameters; the checkpoint contains their trained values. The complete download
also includes the text encoder, video VAE, connectors, tokenizer and configuration
files. Component notices and example inputs are supplied separately.

## Use the S3 mirror

HF is the recommended model source. Its S3 mirror has identical component paths,
sizes and SHA-256; choose either source. Keep the model's `NOTICE` and `licenses/`
files with it; see [component terms](../docs/licenses.md).

After obtaining [S3 access](../docs/access.md), install AWS CLI on the host and
prepare a small CPU download environment from the repository root:

```bash
python3 -m venv work/download-env
work/download-env/bin/pip install boto3
```

Choose the directory for your backend, then download:

```bash
# Trainium:
model_assets="$PWD/work/trainium/model-assets"
# For CUDA, use this instead:
# model_assets="$PWD/work/model-assets"

work/download-env/bin/python toolkit/run.py fetch model/omni_reason/resources/assets.json \
  --output "$model_assets" --profile omni-release --max-bytes 60000000000
aws s3 cp s3://omni-reason-1/releases/v1.0.0/models/omni-reason-1/examples/ \
  "$model_assets/examples/" --recursive --exclude "*" \
  --include "robot/*" --include "colorization-bbb/*" --profile omni-release
```

Use your granted profile; on an authorized EC2 role, omit both `--profile`
options. The model manifest pins 27 runtime files (56.04 GB) and five component
notices. The three example inputs total 6.49 MB and are verified against fixed
hashes by the runner before generation. Add `--offline` to the generation
command in your selected tutorial. Trainium sees its directory as
`/work/model-assets` inside the container.

## Code layout

```text
model/
├── README.md                 Model entry, examples and shared asset access
├── trainium.md               Complete Trainium first-run and Engine guide
├── cuda.md                   Complete CUDA first-run and Python guide
├── performance.md            Optional modes, measurements and fidelity
├── cuda-requirements.txt      CUDA dependencies
├── Dockerfile.neuron          Separate Neuron environment
├── neuron.sh                  Container launcher with explicit chip assignment
├── run.py                    Compatible direct CLI entry
├── omni_reason/
│   ├── cli.py                Shared arguments and backend dispatch
│   ├── assets.py             Verified downloads and local reuse
│   ├── settings.py           Shared generation defaults
│   ├── pipeline.py           CUDA pipeline and public Python API
│   ├── optimization.py       Optional CUDA execution paths
│   ├── components.py         Component save/load interfaces
│   ├── diagnostics.py        CUDA environment checks
│   ├── notices.py            Component agreements
│   ├── neuron/               Trainium runtime, Engine and chip allocation
│   ├── parallel/             Shared distributed execution helpers
│   ├── weights.py            Shared sharded/flat weight reader
│   ├── resources/            Fixed model/example manifests and notices
│   └── _vendor/              Required architecture and upstream helpers
└── tests/                    CLI, assets and runtime contract tests
```

Model owns inference and the weight-loading/parallel helpers shared with training.
The published `omni-reason` package does not include these modules; it talks to Platform.
Inference does not require installing training source.

Use `python model/run.py` or the Python API.
Tests are not installed into the runtime package. After installing the selected
environment, run `python -m unittest discover -s model/tests -v`.
