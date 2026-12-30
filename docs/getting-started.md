# Get the code and prepare your environment

Choose your workflow on the [project homepage](../README.md), then prepare the
checkout once. Each module guide supplies its own complete usage sequence.

For installed commands that work outside a checkout, use the
[terminal installation guide](cli.md). The `omni-reason` package is the hosted
client only: Platform generation and Data and Benchmark downloads. It contains
no model code. Prepare accelerator environments separately.
The source workflow below remains useful for modifying methods and running
training, data construction or paper experiments.

## Get the code

```bash
git clone https://github.com/hokindeng/omni-reason.git
cd omni-reason
mkdir -p work
```

Run guide commands from this root. Downloads, outputs and reports go under
`work/`, using the paths shown in the selected guide.

Each module has its own script: `python model/run.py --help` for inference,
`python training/run.py --help` for training, `python benchmark/evaluate.py --help`
for scoring and `python toolkit/run.py --help` for data tools. These help commands
work before installing any accelerator or download dependencies.

For the exact S3 source snapshot, use `code/manifest.json` under
`s3://omni-reason-1/releases/v1.0.0/`. It records the archive, Git revision,
size and checksum. The standard archive contains runnable source; the complete
archive additionally includes optional production inventories and paper inputs.
A frozen archive is identified by its recorded commit, even if GitHub has newer
code or guides. Use the instructions included with the selected source revision.

## Prepare only the environment you need

- **Model:** choose [Trainium](../model/trainium.md) or
  [CUDA](../model/cuda.md) for an independent
  inference environment, fixed HF assets and a first answer.
- **Training:** follow [training setup](../training/README.md) for data
  encoding, a complete fine-tuning run and generation on one Trainium host.
- **Data and Benchmark:** request access on Platform, then follow
  [access setup](access.md) to sign in with `omni-reason login` and install
  Python and media tools. No AWS account is needed.
- **New task data:** follow [templates](../pipelines/templates/README.md).
  The CPU teaching example generates its own inputs and needs no hosted data.
- **Paper numbers:** follow [reproduction](../experiments/results/README.md).
  CPU Python is enough; the numerical inputs ship with this repository.

From here, stay in the selected guide through its expected output and checks.
Install the Judge environment only when you intend to run new evaluations.
