<h1 align="center">
  <a href="https://omni-reason.com/" aria-label="Omni-Reason website">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-white.svg">
    <img src="assets/logo-black.svg" alt="Omni-Reason" width="420">
  </picture>
  </a>
</h1>

<h2 align="center"><picture><img src="assets/navigation/title-spacer.svg" alt="" width="130" height="32" align="left"></picture><a href="https://platform.omni-reason.com/"><img src="assets/navigation/platform.svg" alt="Platform" width="130" height="32" align="right"></a>Omni-Reason-1</h2>

<p align="center">
  <strong>One video model. 300+ computer vision tasks.</strong><br>
  Give it a video and an instruction. Get the answer as a video.
</p>

<p align="center">
  <a href="https://huggingface.co/Omni-Reason/Omni-Reason-1"><img src="assets/navigation/model.svg" alt="Model" height="32"></a>
  <a href="https://platform.omni-reason.com/data"><img src="assets/navigation/data.svg" alt="Data" height="32"></a>
  <a href="https://platform.omni-reason.com/bench"><img src="assets/navigation/benchmark.svg" alt="Benchmark" height="32"></a>
  <a href="https://omni-reason.com/paper"><img src="assets/navigation/paper.svg" alt="Paper" height="32"></a>
</p>

**“Omni-Reason: A General Video Model That Solves More Than 100 Computer Vision Tasks.”**

Omni-Reason pairs a general video model with unified data and a benchmark spanning **340 visual task types**. Through our training, the model now could reliably solve more than 100 tasks. Give it a video and an instruction to track objects, restore or edit footage, reason about visual constraints, or predict goal-directed actions. Add a separate reference when the task needs appearance, identity or other context. The model returns a video answer: tracked objects, restored or edited footage, or a predicted continuation that you can preview, download and evaluate.

[Try Platform](https://platform.omni-reason.com/) in your browser. This free, non-commercial research service provides video generation and a private Gallery. [Create an account ↗](https://platform.omni-reason.com/register). You can also run the model on your own hardware with the guides below, under its component licenses.

Prefer a terminal? [Install the CLI](docs/cli.md) for hosted generation and for Data and Benchmark downloads.

## One shared interface for hundreds of visual tasks

Omni-Reason-Data and Omni-Reason-Bench express **340 task types** through the same video interface. Omni-Reason-1 learns from 170 of them and generates video answers using either of the two input types below.

<!-- media:homepage:start -->
<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg"><img src="assets/overview.svg" alt="Model interface and the two data paradigms" width="760"></picture></p>

<a href="https://huggingface.co/Omni-Reason/Omni-Reason-1/resolve/main/media/showcase/model-tour.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/showcase/model-tour-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="assets/showcase/model-tour-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="assets/showcase/model-tour-dark.webp"><img src="assets/showcase/model-tour-light.webp" alt="Model interface and the two data paradigms" width="100%"></picture></a>

[Media credits](assets/CREDITS.md)

<!-- media:homepage:end -->

TV2V (text + video → video) uses a video and an instruction; RV2V (reference + video → video) adds independent references. Training pairs these inputs with target videos; inference produces new video answers. [Explore the data](data/README.md) or [inspect recorded model outputs](experiments/inference/README.md).

## Omni-Reason-1 leads on Omni-Reason-Bench

Omni-Reason-1 passes **101 of 170 task types** in the Main evaluation. A task passes when at least three of its five evaluation samples explicitly pass. Transfer tests a separate set of task types outside fine-tuning.

<!-- paper-highlights:start -->
**Main · 170 task types**

| Model | Task passes · 0–170 | Passed |
| :--- | :--- | ---: |
| **Omni-Reason-1** | <img src="assets/results-main-ours.svg" width="240" height="12" alt=""> | **101** |
| MiniMax H3 | <img src="assets/results-main-minimax-h3-local.svg" width="240" height="12" alt=""> | 19 |
| Cosmos3 Super | <img src="assets/results-main-cosmos3-super-v2v.svg" width="240" height="12" alt=""> | 11 |
| HY-OmniWeaving | <img src="assets/results-main-hy-omniweaving-v2v.svg" width="240" height="12" alt=""> | 7 |
| Cosmos3 Nano | <img src="assets/results-main-cosmos3-nano-v2v.svg" width="240" height="12" alt=""> | 7 |
| Wan VACE 14B | <img src="assets/results-main-wan-vace-14b-v2v.svg" width="240" height="12" alt=""> | 6 |
| LTX-2.3 Dev | <img src="assets/results-main-ltx-2.3-dev-v2v.svg" width="240" height="12" alt=""> | 4 |
| LTX-2.3 Extend | <img src="assets/results-main-ltx-2.3-extend-local.svg" width="240" height="12" alt=""> | 3 |
| LTX-2.3 Base | <img src="assets/results-main-ltx-native-v2v-base.svg" width="240" height="12" alt=""> | 1 |

**Mini · sample passes:**

Omni-Reason-1 **84/141 (59.6%)**; Kling O3 Standard, the strongest evaluated baseline in this setting, 34/141 (24.1%).

**Transfer · task passes:**

Omni-Reason-1 **16/170 (9.4%)**; LTX-2.3 Base without fine-tuning, 2/170 (1.2%).

Mini uses the paper’s 141 fixed common samples; downloadable Benchmark Mini contains 170 samples.
<!-- paper-highlights:end -->

[Complete model and capability tables](experiments/results/tables.md) · [Reproduce the numbers on your own](experiments/results/README.md)

## Quick start

### Use Platform

Open [Platform](https://platform.omni-reason.com/) in your browser, or use your account from the terminal. In an activated Python 3.11+ environment, from the repository root:

```bash
python -m pip install omni-reason
omni-reason login
omni-reason tv2v "Create a frame-aligned depth visualization. Show the nearest surfaces in dark purple or blue and the farthest in dark red." \
  --input assets/examples/custom-colorization-cuda.mp4 --output answer.mp4
```

This submits a short clip shipped in `assets/examples/` to Platform, waits and saves the answer as `answer.mp4`. Add `--dry-run` to check the input first, without signing in. No local model or GPU is needed. See the [CLI guide](docs/cli.md) for environment setup and your own inputs.

### Run the model fast on Amazon Trainium

Follow the [Trainium tutorial](model/trainium.md) to prepare Neuron, assign chips and run the robot example. For repeated requests, the Trainium Engine keeps the model loaded; the [hardware study](experiments/setup/hardware-scaling/README.md) explains measured performance and output fidelity.

We also provide a [NVIDIA GPU / CUDA tutorial](model/cuda.md). Both routes include verified example inputs and produce `sample_000.mp4` plus the inference settings, without a Data or Benchmark download. The [model guide](model/README.md) covers hardware requirements, the Python API and offline use.

## Explore more: training, data, benchmarks and data creation

**Train models, use visual-task data, compare systems, or build your own dataset.** Each resource has its own guide and can be used independently.

| Resource | What you can build on |
| --- | --- |
| **[Train your model](training/README.md)** | The actual Trainium training code: fine-tune on your tasks, save and resume, then export for GPU inference. |
| **[Use Omni-Reason-Data](data/README.md)** | **340 tasks and 30.66 million sample pairs** in a shared video format, for training, analysis and method development. Download only the tasks you need. |
| **[Evaluate with Omni-Reason-Bench](benchmark/README.md)** | Fixed Main, Transfer and Mini samples, task-level success and coverage reporting. Connect your model and your own Judge API. |
| **[Create your own data](pipelines/README.md)** | **340 original task pipelines**, reusable templates and an agent skill: understand the construction methods, then build, check and export new tasks from your own material. |

Model weights are on **Hugging Face**, with a matching versioned **S3 mirror**. [Data](https://platform.omni-reason.com/data) and [Benchmark](https://platform.omni-reason.com/bench) are requested and downloaded through **Platform**; recorded outputs use the S3 [access process](docs/access.md). GitHub holds the implementation, guides, indexes and lightweight illustrations.

<details>
<summary>Repository map and technical references</summary>

```text
omni-reason/
├── model/          Run Omni-Reason-1 on a new input
├── training/       Fine-tune on Trainium and export a model
├── data/           Read and obtain task data
├── benchmark/      Fixed samples and evaluation
├── pipelines/
│   ├── tasks/      The 340 production implementations
│   └── templates/  Create new tasks; includes the agent skill
├── experiments/
│   ├── results/    Result tables and numerical reproduction
│   ├── setup/      Settings, training records and hardware study
│   └── inference/  Recorded model outputs
├── toolkit/        Shared data and transfer implementation
├── docs/           Setup, access and technical references
├── assets/         Project illustrations and their sources
└── tools/          Shared utilities and release support
```

[Documentation references](docs/README.md) · [Download locations](docs/downloads.md)

</details>

## Citation and contribution

Use the [paper citation](docs/paper.md) when building on this work.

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

Contributions, [new tasks](pipelines/templates/README.md) and usage reports (hokind@andrew.cmu.edu) are welcome.

Our original contributions use Apache-2.0. Third-party code, data and model components retain their applicable conditions; see [component licenses](docs/licenses.md).
