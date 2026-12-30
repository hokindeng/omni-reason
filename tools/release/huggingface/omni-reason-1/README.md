---
pretty_name: Omni-Reason-1
license: other
pipeline_tag: video-to-video
---

<div class="dark:hidden"><p align="center"><a href="https://omni-reason.com/" aria-label="Omni-Reason website"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/logo-black.svg" alt="Omni-Reason" width="420"></a></p></div>
<div class="hidden dark:block"><p align="center"><a href="https://omni-reason.com/" aria-label="Omni-Reason website"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/logo-white.svg" alt="Omni-Reason" width="420"></a></p></div>

<div style="display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr); align-items: center; gap: 12px; margin: 24px 0 16px;"><span aria-hidden="true"></span><h1 id="omni-reason-1" style="margin: 0; text-align: center;">Omni-Reason-1</h1><a href="https://platform.omni-reason.com/" style="display: inline-flex; justify-self: end; max-width: 100%;"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/navigation/platform.svg" alt="Platform" height="32" style="display: inline-block; margin: 0; height: auto; max-width: 100%;"></a></div>

**“One video model. 300+ computer vision tasks.”**

Omni-Reason pairs a general video model with unified data and a benchmark
spanning **340 visual task types**.

<div style="display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 6px;"><a href="https://github.com/hokindeng/omni-reason" style="display: inline-flex;"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/navigation/code.svg" alt="Code" height="32" style="display: inline-block; margin: 0; height: 32px; width: auto;"></a><a href="https://github.com/hokindeng/omni-reason/tree/main/model" style="display: inline-flex;"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/navigation/architecture.svg" alt="Architecture" height="32" style="display: inline-block; margin: 0; height: 32px; width: auto;"></a><a href="https://platform.omni-reason.com/data" style="display: inline-flex;"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/navigation/data.svg" alt="Data" height="32" style="display: inline-block; margin: 0; height: 32px; width: auto;"></a><a href="https://platform.omni-reason.com/bench" style="display: inline-flex;"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/navigation/benchmark.svg" alt="Benchmark" height="32" style="display: inline-block; margin: 0; height: 32px; width: auto;"></a><a href="https://omni-reason.com/paper" style="display: inline-flex;"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/navigation/paper.svg" alt="Paper" height="32" style="display: inline-block; margin: 0; height: 32px; width: auto;"></a></div>

[Run on Trainium](https://github.com/hokindeng/omni-reason/blob/main/model/trainium.md) ·
[Run on GPU](https://github.com/hokindeng/omni-reason/blob/main/model/cuda.md) ·
[Training](https://github.com/hokindeng/omni-reason/tree/main/training) ·
[API and CLI guide](https://platform.omni-reason.com/api)

**“Omni-Reason: A General Video Model That Solves More Than 100 Computer Vision Tasks.”**

Omni-Reason-1 is a **13B video-to-video model**. Give it a video, an instruction
and optional reference media; it generates a video answer to the task.
The model is trained on a 170-task subset of
Omni-Reason-Data.

**Platform:** free hosted access for non-commercial research;
[create an account ↗](https://platform.omni-reason.com/register).

## One shared interface for hundreds of visual tasks

<!-- media:hf-model:start -->
<div class="dark:hidden"><p align="center"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/overview.svg" alt="Model interface and the two data paradigms" width="760"></p></div>
<div class="hidden dark:block"><p align="center"><img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/overview-dark.svg" alt="Model interface and the two data paradigms" width="760"></p></div>

<div class="dark:hidden"><video controls playsinline autoplay muted loop preload="metadata" poster="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour-light-poster.png"><source src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour-light.webm" type="video/webm"><source src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour.mp4" type="video/mp4"></video></div>
<div class="hidden dark:block"><video controls playsinline autoplay muted loop preload="metadata" poster="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour-dark-poster.png"><source src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour-dark.webm" type="video/webm"><source src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour-dark.mp4" type="video/mp4"></video></div>

[Media credits](https://huggingface.co/Omni-Reason/Omni-Reason-1/blob/main/media/CREDITS.md)

<!-- media:hf-model:end -->

## Model summary

| Item | Value |
| --- | --- |
| Interface | Input video + instruction + optional Reference → answer video |
| Generation model | **13B**; bfloat16 shards in `transformer/` |
| Inference backends | Trainium2 / Neuron; NVIDIA GPUs / CUDA in a separate environment |
| First-run hardware | Trainium: one Trainium2 chip; CUDA examples: at least 48 GB VRAM and 64 GiB host RAM |

The 13B label refers to the generation transformer: **13,124,889,728 parameters**
(approximately 13.125 billion). Fine-tuning updates these parameters; the
checkpoint contains their trained values. Text encoders and other supporting
components are outside this parameter count.

## Omni-Reason-1 leads on Omni-Reason-Bench

Omni-Reason-1 passes **101 of 170 Main tasks**. A task requires at least three
explicit sample passes out of five.

<!-- paper-highlights:start -->
**Main · 170 task types**

| Model | Task passes · 0–170 | Passed |
| :--- | :--- | ---: |
| **Omni-Reason-1** | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-ours.svg" width="240" height="12" alt=""> | **101** |
| MiniMax H3 | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-minimax-h3-local.svg" width="240" height="12" alt=""> | 19 |
| Cosmos3 Super | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-cosmos3-super-v2v.svg" width="240" height="12" alt=""> | 11 |
| HY-OmniWeaving | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-hy-omniweaving-v2v.svg" width="240" height="12" alt=""> | 7 |
| Cosmos3 Nano | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-cosmos3-nano-v2v.svg" width="240" height="12" alt=""> | 7 |
| Wan VACE 14B | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-wan-vace-14b-v2v.svg" width="240" height="12" alt=""> | 6 |
| LTX-2.3 Dev | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-ltx-2.3-dev-v2v.svg" width="240" height="12" alt=""> | 4 |
| LTX-2.3 Extend | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-ltx-2.3-extend-local.svg" width="240" height="12" alt=""> | 3 |
| LTX-2.3 Base | <img src="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/results-main-ltx-native-v2v-base.svg" width="240" height="12" alt=""> | 1 |

**Mini · sample passes:**

Omni-Reason-1 **84/141 (59.6%)**; Kling O3 Standard, the strongest evaluated baseline in this setting, 34/141 (24.1%).

**Transfer · task passes:**

Omni-Reason-1 **16/170 (9.4%)**; LTX-2.3 Base without fine-tuning, 2/170 (1.2%).

Mini uses the paper’s 141 fixed common samples; downloadable Benchmark Mini contains 170 samples.
<!-- paper-highlights:end -->

[Full tables and definitions](https://github.com/hokindeng/omni-reason/blob/main/experiments/results/tables.md).

## Included resources

This repository supplies the generation transformer, video VAE, text encoder,
tokenizer, connectors and scheduler, plus robot-highlighting and reference-guided
colorization inputs. The 27 runtime files total **56.04 GB**
(56,040,245,137 bytes), excluding component notices and example inputs.
Allow extra space for the environment and outputs. These examples require no
benchmark download.

```text
model_index.json
transformer/
vae/
text_encoder/
tokenizer/
connectors/
scheduler/
examples/
├── robot/
└── colorization-bbb/
```

The component mirror is `s3://omni-reason-1/releases/v1.0.0/models/omni-reason-1/`.
The payload paths, sizes and SHA-256 match; HF is the recommended model source.
Data and Benchmark are separate resources on Platform:
[Data](https://platform.omni-reason.com/data) ·
[Benchmark](https://platform.omni-reason.com/bench).

## Generate your first answer

[Create an account](https://platform.omni-reason.com/register) on Omni-Reason Platform
to generate, preview and download video answers. Web, API and CLI share
your account and private Gallery. The developer guide is public; submitting
tasks requires sign-in; installing the client from PyPI does not.
Access and usage are subject to available research capacity. You can also
self-host the model under its component licenses using the tutorials below.

Prefer a terminal? With Python 3.11+, run:

```bash
python -m pip install omni-reason
omni-reason login
omni-reason tv2v "Highlight the visible robot in green." --input input.mp4 --output answer.mp4
```

The command submits your video, waits and downloads the answer;
no local model weights or accelerator are needed. The
[terminal guide](https://github.com/hokindeng/omni-reason/blob/main/docs/cli.md#generate-a-video-on-platform)
has the full command list; add a separate reference with `rv2v --reference`. The [API guide](https://platform.omni-reason.com/api)
covers direct integration.

To run the model on your own hardware, use the guides below; the `omni-reason`
command is for Platform.

### Run fast on Amazon Trainium

Start with the [Trainium tutorial](https://github.com/hokindeng/omni-reason/blob/main/model/trainium.md).
It needs a Trainium2 host with the Neuron driver and Docker, uses one chip for the
first run, and downloads the included example; there is no need to download Data
or Benchmark. After the setup, run the robot-highlighting example on chip 0:

```bash
bash model/neuron.sh "$PWD/work/trainium" 0 --example robot --output /work/robot-output
```

#### Alternative: NVIDIA GPU

The same model components also run on an NVIDIA GPU with at least 48 GB VRAM and
64 GiB host RAM for the examples. Follow the
[CUDA tutorial](https://github.com/hokindeng/omni-reason/blob/main/model/cuda.md), then run the same example:

```bash
work/model-env/bin/python model/run.py --example robot --output work/robot-output
```

#### Output and your own media

Both write `sample_000.mp4` and `inference-config.json` in the chosen output
directory; Trainium also writes an execution receipt. The first run generates
25 frames at 24 fps, about one second, from the beginning of the input.

In the selected tutorial, replace the example with `--source`, `--prompt` and
optional `--ref` to use your own media. The Trainium container reads inputs under
`/work`; its guide explains the corresponding host directory.
Both guides include authentication, offline assets and troubleshooting.
The [shared asset guide](https://github.com/hokindeng/omni-reason/blob/main/model/README.md#use-the-s3-mirror)
covers the matching S3 mirror.

Input, output and video-reference windows can be selected independently. Use
the instruction to describe editing or prediction; the window controls set the
observed footage and answer length. Follow the concrete examples in the
[Trainium](https://github.com/hokindeng/omni-reason/blob/main/model/trainium.md#select-input-and-reference-windows)
or [CUDA](https://github.com/hokindeng/omni-reason/blob/main/model/cuda.md#select-input-and-reference-windows)
guide. Self-hosted start offsets are 24-fps frame indices; hosted Platform
controls use seconds. The current hosted service selects up to four seconds
from an upload and supports both image and video references.

## Continue with repeated requests

Use the Trainium Engine or CUDA Python pipeline to keep the model loaded.
Both can retain up to four recently used exact instruction encodings;
each request still encodes its own media. Follow your hardware guide's Python example.

[Performance choices](https://github.com/hokindeng/omni-reason/blob/main/model/performance.md)
explain Trainium layouts and optional CUDA acceleration. Default CUDA reuse was
exact in the paired checks; optional fast/compiled and advanced Trainium CP
layouts can change pixels and task behavior. The
[hardware study](https://github.com/hokindeng/omni-reason/tree/main/experiments/setup/hardware-scaling)
reports sampling latency, throughput and fidelity separately from task-success scores.

## Fine-tune on your own video tasks

The [Trainium training guide](https://github.com/hokindeng/omni-reason/tree/main/training)
takes your input/target videos through encoding, training, complete checkpoint
recovery and export. Use this repository's weights to initialize a new fine-tuning
run, then generate video answers on the same Trainium host. No GPU is needed.

Encoding on the host CPU, training on 16 Trainium2 chips, export and generation on
one chip have been run in sequence on one `trn2.48xlarge`. A separate 16-chip test
reached identical states after continuous training and a cold restart. The guide includes a small end-to-end example and hardware/storage
requirements. Historical encoded training data and the paper's optimizer state
are not supplied; this is a workflow for your own tasks, not exact paper retraining.

## Evaluation and limitations

The included examples generate 25-frame videos. Inspect the actual answers:
successful execution does not guarantee task completion. The guide includes an
object-removal failure as well as robot and Reference examples.
These examples are not a reproduction of the paper's full evaluation. See
[recorded inference](https://github.com/hokindeng/omni-reason/blob/main/experiments/inference/README.md)
and [offline results](https://github.com/hokindeng/omni-reason/blob/main/experiments/results/README.md)
for the paper experiments. Longer videos, other resolutions and other devices
may require more resources.

The separately available corpus is described in the [data guide](https://github.com/hokindeng/omni-reason/blob/main/data/README.md).

## Citation and support

<!-- citation:start -->
```bibtex
@misc{omni_reason_2026,
  title={Omni-Reason: A General Video Model That Solves More Than 100 Computer Vision
    Tasks},
  author={{Omni-Reason Team}},
  year={2026}
}
```
<!-- citation:end -->

See [paper and citation](https://github.com/hokindeng/omni-reason/blob/main/docs/paper.md). For questions or resource access, use the [project access guide](https://github.com/hokindeng/omni-reason/blob/main/docs/access.md).

Our original contributions use Apache-2.0. The complete model includes LTX-derived
components and a Gemma encoder, each subject to its own agreement. Keep the
`NOTICE` and `licenses/` files with the model; see
[component terms](https://github.com/hokindeng/omni-reason/blob/main/docs/licenses.md).
