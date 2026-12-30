# Train Omni-Reason on Trainium

**“Fine-tune Omni-Reason on your own video tasks with Trainium, save and resume
training, then export the model and generate answers on the same host.”**

The export uses the same component format as [model/](../model/README.md).
Every step below runs on one Trainium host; no GPU is needed. The model scripts
in [model/](../model/README.md) read the same export on Trainium or CUDA.

**First run: encode → train → save and resume → export → generate.**
The whole sequence has been run on one `trn2.48xlarge` with no GPU: encoding on
the host CPU, six updates on 16 Trainium2 chips, export, and a video answer from
the exported model on one chip. Cold recovery was tested in a separate run.
See [tested scope](../docs/acceptance.md) for the checks and their limits.

The implementation comes from the training used for Omni-Reason. It retains the
flow-matching objective, optimizer, tensor/data parallelism and complete recovery
state. The released model supplies the initialization and frozen components.
Historical encoded corpora and the paper's optimizer state are not distributed.

## Complete your first training run

### What the first run produces

The included example creates short videos of a moving red circle and matching
binary segmentation targets. A six-update run exercises the full training path;
it is not intended to establish task quality. You obtain a complete checkpoint,
a component model and a video answer from the regular model runner.

Training updates the generation transformer. The video VAE, text encoder and
connectors remain frozen. Each example supplies an instruction, source video,
target video and optional independent reference media.

### Prepare the host and environment

| Stage | Environment |
| --- | --- |
| Encode data | The training container, on the Trainium host's CPU |
| Train, resume and export | One `trn2.48xlarge`: 16 Trainium2 chips, 64 logical cores with LNC=2 |
| Generate an answer | The [Trainium model container](../model/trainium.md), on one chip of the same host |
| Storage | 56.04 GB of model assets, encoded data, compilation cache and complete checkpoints |

The recipe uses TP=4, SP=1, FSDP=16, one sample per microbatch and two accumulated
microbatches: **global batch 32**. Each complete checkpoint uses about **192 GB**:
166 GB of distributed training state and 26 GB of consolidated transformer weights.
Use durable storage with enough room for both the interrupted and final states.

Use the official **Deep Learning AMI Neuron, Ubuntu 26.04, SDK 2.33.1** on your
Trainium host, with its Neuron driver installed and Docker available. The
[official installation guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/get-started/quickstart-torch-neuron.html)
describes host setup. The container pins native TorchNeuron 2.14, its compiler,
runtime and the model dependencies; it does not require a private training image.

From the repository root on Trainium, build the training and model containers:

```bash
docker build -t omni-reason-training -f training/Dockerfile .
docker build -t omni-reason-neuron:1.0.0 -f model/Dockerfile.neuron .
```

The training build excludes downloaded weights, data and run outputs from its context.

`training/neuron.sh` gives the container access to this host's Neuron devices and
mounts the repository read-only. Its first argument is your persistent working
directory, visible as `/work` inside the container. It does not create cloud
instances or change access permissions.

`model/neuron.sh` does the same for the model container, followed by the chip to
use. Give both scripts the same working directory, so that assets, encoded data
and exports are shared without copying. Create that directory on durable storage
before starting, and make it writable by the user running Docker.

Preparation verifies model and encoding hashes; the model runner verifies the
export before loading it. Inference needs the exported model, not the roughly
192 GB optimizer and recovery checkpoint.

### Encode a small dataset

Download the published assets, create the example and encode it:

```bash
bash model/neuron.sh /mnt/omni-training 0 --download-only
bash training/neuron.sh /mnt/omni-training example --output /work/training-example
bash training/neuron.sh /mnt/omni-training encode \
  --manifest /work/training-example/train.jsonl --assets /work/model-assets \
  --output /work/encoded
```

Encoding uses a CUDA GPU when one is present and the host CPU otherwise. There is
no Neuron encoding path yet, so on Trainium it runs on the CPU. The 16 example
videos took 28 seconds on a `trn2.48xlarge`, including model loading. For a large
dataset you can also [encode on a separate GPU host](#optional-use-a-gpu-host).

The encoder writes source/target/reference latents, text conditions, a sample
manifest and `encoding.json` with content hashes and encoding settings. These are
new encodings of your inputs. Existing output directories are preserved: choose
a new directory to re-encode.

To use your own material, replace the example manifest with JSONL records:

```json
{"id":"sample-001","task_family":"segmentation","sources":["input.mp4"],"target":"mask.mp4","prompt":"Show the moving object in white on black.","references":[]}
```

Paths are relative to the manifest. IDs must be unique. `sources` and `target`
are aligned videos; `references` can contain independent images or videos.
The target is the answer to learn and is never an inference input. Default
encoding uses 25 frames at 24 fps, 448 × 256 pixels, preserving aspect ratio
before center cropping. Ensure source and target describe the same interval.
Use `--frames` and `--bucket H W` to choose another supported shape before training.

If you move the encoded directory, keep its relative paths intact. You can also
obtain the identical model through the [S3 mirror](../model/README.md#use-the-s3-mirror).

### Train and inspect the first run

```bash
bash training/neuron.sh /mnt/omni-training prepare \
  --assets /work/model-assets --encoded /work/encoded \
  --config training/configs/trainium.yaml --run /work/runs/first
bash training/neuron.sh /mnt/omni-training train --run /work/runs/first
```

Preparation verifies assets, encoded files and packed samples, then binds the
code and configuration to the run. The terminal shows one worker's loss and
completed updates; complete logs from all workers are retained under `sessions/`.
The first step includes compilation and can take substantially longer
than later steps. The default recipe saves complete state after the final update.

```text
runs/first/
├── train.yaml, runtime.json   Resolved training configuration
├── bundle.json               Code and input identity
├── resources.json            Model and encoded-data locations
├── sessions/                 Per-process training events and console logs
├── full-state/step-…/         Complete resumable state and completion receipt
└── weights/step-…/            Consolidated generation-transformer weights
```

Only a checkpoint with `complete.json` is complete. A partially written folder
is not a recovery point. Do not edit bound inputs, code or configuration within
a run; prepare a new run when those change.

### Save, stop and resume

To exercise an interruption, prepare a separate run named `recovery`, then
request a stop at update two **before** starting training:

```bash
bash training/neuron.sh /mnt/omni-training prepare \
  --assets /work/model-assets --encoded /work/encoded \
  --config training/configs/trainium.yaml --run /work/runs/recovery
bash training/neuron.sh /mnt/omni-training stop --run /work/runs/recovery --at 2
bash training/neuron.sh /mnt/omni-training train --run /work/runs/recovery
bash training/neuron.sh /mnt/omni-training resume --run /work/runs/recovery \
  --checkpoint /work/runs/recovery/full-state/step-000000002
```

If training is already running, issue `stop --run …` from another terminal;
it saves at the next completed update boundary. Resume restores model and Adam
state, learning-rate schedule, random generators, sampler cursor and completed
updates, using the same code, inputs, container image and parallel topology.
Keep the built image for the lifetime of a run; recovery across framework or
compiler upgrades is outside the verified workflow.

Starting from the published BF16 weights creates a **new fine-tuning run** with
a fresh optimizer. Loading your own complete checkpoint resumes that run.
Neither operation reconstructs the paper's original data stream or optimizer.

### Export and generate a video answer

After six updates:

```bash
bash training/neuron.sh /mnt/omni-training export --run /work/runs/first \
  --checkpoint /work/runs/first/full-state/step-000000006 \
  --output /work/exports/first
```

The export contains the trained transformer, unchanged frozen components and
an `export.json` integrity record. `/work/exports/first` in the container is
`/mnt/omni-training/exports/first` on the Trainium host. After training has
finished and released the chips, use the same runner as the published model:

```bash
bash model/neuron.sh /mnt/omni-training 0 --checkpoint /work/exports/first \
  --source /work/training-example/00-source.mp4 \
  --prompt "Output a binary segmentation video of the moving red circle. Render the circle white and everything else black." \
  --output /work/trained-answer
```

Open `/mnt/omni-training/trained-answer/sample_000.mp4`. Its companion
`inference-config.json` records the export identity and generation settings.
For shared local storage only, `export --link-frozen` saves space by linking
frozen components; such an export is not a self-contained transferable directory.
Exports include `NOTICE`, component agreements in `licenses/`, and the training
modification record in `export.json`. Keep them with the model. Fine-tuning does
not remove the upstream [component conditions](../docs/licenses.md).

## Optional: use a GPU host

The encoded data and the export are portable. You can encode on a GPU host, or
run the exported model there, using the same Git revision and the
[CUDA model environment](../model/cuda.md#prepare-the-environment-and-assets):

```bash
work/model-env/bin/python model/run.py --download-only
work/model-env/bin/python training/run.py example --output work/training-example
work/model-env/bin/python training/run.py encode \
  --manifest work/training-example/train.jsonl --assets work/model-assets \
  --output work/training-encoded
```

Copy complete directories over your own SSH connection or private object storage,
keeping their contents and relative paths intact:

| Transfer | Source → destination |
| --- | --- |
| Before training | GPU `work/training-encoded/` → Trainium `/mnt/omni-training/encoded/` |
| After export | Trainium `/mnt/omni-training/exports/first/` → GPU `work/exports/first/` |

To generate from the export on the GPU host, see
[use a model you trained](../model/cuda.md#use-a-model-you-trained).

## Extend the run

Copy `configs/trainium.yaml`, choose the task's learning rate and step count,
then prepare a new run. Keep the documented parallel configuration for the
first full-size run. Increase `grad_accum` for a larger effective batch while
keeping the supported `batch_size: 1`. Set `runtime.checkpoint.full_every` for
periodic complete saves and budget storage for each retained state.
The starter recipe requests a safe save-and-stop after 20 hours or when free
space falls below 300 GB. Adjust `runtime.safety` for your run and storage budget.

Six updates test the mechanism, not convergence. Inspect held-out video answers
and use the [Benchmark workflow](../benchmark/README.md) to evaluate your own
model. The [paper training records](../experiments/setup/training/README.md)
describe the original experiment rather than a promise of exact reproduction.

## Layout

```text
training/
├── README.md                 Start here
├── run.py                    Encode, prepare, train, resume and export
├── Dockerfile, neuron.sh     Reproducible environment and device access
├── configs/                  Trainium recipe
├── omni_reason_training/
│   ├── core/                 Training objective, optimizer and checkpoint tensors
│   ├── data/                 Training dataset and resumable sampling
│   └── engine/               Run lifecycle and complete recovery
└── tests/                    Training and cold-resume acceptance
```

The architecture, media processing, distributed helpers, weight reader and
frozen text/VAE components are shared with `model/`. Training runs from this
source tree or its container; it is not a separate Python distribution.
