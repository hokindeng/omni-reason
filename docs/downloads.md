# Downloads

Release version: **v1.0.0**. S3 root:
`s3://omni-reason-1/releases/v1.0.0/`.

For the model, use the [complete HF package and model guide](../model/README.md).
Data and Benchmark are requested on [Platform](#platform); other S3 resources
need [access](access.md). Paths in this
table are relative to the S3 root.

| Resource | Location | Contents / guide |
| --- | --- | --- |
| Final data | `data/task-downloads.json` | 340 tasks; [select tasks and samples](../data/README.md) |
| Main benchmark | `benchmark/full/main/task-downloads.json` | 850 samples across 170 tasks |
| Transfer benchmark | `benchmark/full/transfer/task-downloads.json` | 849 samples across 170 tasks |
| Mini benchmark | `benchmark/mini/task-downloads.json` | 170 first samples; [benchmark guide](../benchmark/README.md) |
| Model outputs | `inference/manifest.json` | [Model and experiment directory](../paper/inference/README.md) |
| Selected model/task outputs | `inference/task-downloads.json` | Main, Transfer and Mini; repeat `--model` and `--task` with `python toolkit/run.py download-outputs` |
| Omni-Reason-1 components | `models/omni-reason-1/model_index.json` | Transformer, VAE, text conditioning and sampling; [setup and inference](../model/README.md) |
| Complete model runtime | `models/omni-reason-1/assets.json` | 27 files / 56.04 GB; example inputs are listed separately |
| Benchmark task downloads | `benchmark/<view>/task-downloads.json` | Select mini, full/main or full/transfer, then task keys |
| Paper scalar results | `results/download.json` | About 8 MB; [one-command reproduction](../paper/results/README.md) |
| Hardware-scaling evidence | `results/hardware-scaling/download.json` | Timing, throughput and fidelity; [experiment guide](../paper/experiments/hardware-scaling/README.md) |
| Source archives | `release.json` → `code_archives` | Exact source revisions and complete-resource archives |
| Python package | `code/python/manifest.json` | The `omni-reason` wheel and source distribution with checksums; [installation guide](cli.md) |

The source media behind Final data totals about 81.11 TB and remains in its
`tv2v-data` and `rv2v-data` buckets. The release stores version-bound indexes; start with a
few selected samples instead of requesting the entire corpus.

## Hugging Face

Hugging Face hosts the model only, under
[Omni-Reason](https://huggingface.co/Omni-Reason).

| Repository | Purpose | Availability |
| --- | --- | --- |
| [Omni-Reason/Omni-Reason-1](https://huggingface.co/Omni-Reason/Omni-Reason-1) | Complete runtime assets, example inputs and model guide | HF download; sign in with an authorized account if required |

## Platform

| Page | Purpose | Availability |
| --- | --- | --- |
| [Omni-Reason-Data](https://platform.omni-reason.com/data) | 340 tasks: directory, format, application | Free account, reviewed application, sign-in with the `omni-reason` command |
| [Omni-Reason-Bench](https://platform.omni-reason.com/bench) | Mini, Main and Transfer: directory, protocol, application | Free account, reviewed application, sign-in with the `omni-reason` command |

## Verification

Model and Benchmark manifests bind sizes and SHA-256 hashes. `python toolkit/run.py fetch`
validates downloaded bytes and resumes interrupted S3 files; `omni-reason data download`
adds explicit task selection and fixed Benchmark task extraction. Final-data
retrieval verifies versions, sizes and ETags and records local SHA-256; it does
not invent an upstream SHA-256 where none was supplied. It selects exact
S3 versions. The model's [asset manifest](../model/omni_reason/resources/assets.json)
includes all files needed by the tested CUDA and Trainium setups.

`release.json` identifies the selected S3 payloads and their source revision.
Use the archive listed there when you need that exact source revision; a newer
GitHub documentation revision need not be identical to an older source archive.
