# Release files and entry points

| Location | Contents |
| --- | --- |
| GitHub | Task pipelines, usable templates/skill, data tools, model/training/Judge code, paper result reproduction and small indexes |
| S3 | Final data indexes, benchmark media, recorded inference videos, the matching complete model mirror and code/result archives |
| Hugging Face | Complete Omni-Reason-1 runtime assets, example inputs and model guide, under `Omni-Reason` |
| Platform | Data and Benchmark pages, applications and download tokens (media stay on S3) |

S3 version root: `s3://omni-reason-1/releases/v1.0.0/`.

```text
data/<tv2v|rv2v>/Task_<id>/       exact-version Final indexes
benchmark/full/main/            170 tasks, 850 samples
benchmark/full/transfer/        170 tasks, 849 samples
benchmark/mini/                 170 tasks, 170 first samples
inference/full/main/<model>/     nine models
inference/full/transfer/<model>/ two models
inference/mini/<model>/          thirteen models, common 141 each
inference/mini-additional/       83 other recorded closed-model outputs
inference/progression/          recorded training progression
inference/scaling/              recorded data-scale experiments
inference/external/             V2VBench, VACE and VBench; both models
models/omni-reason-1/            27 model components (56.04 GB) and examples/
code/                          source/toolkit archives
results/                       saved judgments, metrics and reproduction
results/hardware-scaling/       hardware timings, fidelity and experimental outputs
```

GitHub keeps experiment guides and indexes under `experiments/`. The S3 payloads
remain under `inference/` and `results/`; the two platforms do not need identical
code/documentation directory trees. Model payloads are the exception: HF and
the S3 model mirror use the same relative paths, sizes and SHA-256.

[Training](../training/README.md) starts from these published model assets.
Users keep their new encodings, complete training checkpoints and exported models
in their own storage. A fine-tuned export does not replace the published HF model
or its S3 mirror; historical encoded corpora and optimizer states are not included.

Benchmark Mini contains 170 samples; the paper's common comparison uses 141.
Full/Transfer has 849 benchmark samples and 827 recorded generated outputs per
evaluated model. Missing outputs stay missing, with the original scientific
denominators retained. The extra 83 recorded closed-model outputs are outside
the fixed common 141 comparison.

Start with [benchmark download](../benchmark/README.md), [Final data download](../data/README.md), [the model](../model/README.md), or [offline result reproduction](../experiments/results/README.md). Use [access and support](access.md) for hosted resources and [downloads](downloads.md) for current availability.

The [hardware study](../experiments/setup/hardware-scaling/README.md) lives inside
GitHub's existing `experiments/setup/`; its versioned artifacts live inside S3's
existing `results/`. It does not replace the primary task-success archive.
Platform software, user media and recovery records belong to the separate Platform
service namespace, outside this release's code and scientific-resource archives.
