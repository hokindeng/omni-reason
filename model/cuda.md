# Run Omni-Reason-1 on CUDA

**“Generate a video answer on your NVIDIA GPU, then use your own video and optional references.”**

[Model overview](README.md) · [Trainium guide](trainium.md)

Start with the robot-highlighting example shown in the [model overview](README.md#see-the-example).
The first run generates 25 frames at 24 fps, about one second.

## Prepare the environment and assets

| Requirement | What to prepare |
| --- | --- |
| Machine | Linux and a CUDA GPU; allow at least 48 GB GPU memory and 64 GiB host RAM for the examples |
| Environment | Python 3.13, PyTorch 2.11 and CUDA 13.0; installation below |
| Storage | 56.04 GB for the complete component model, plus space for the environment, inputs and outputs |
| Access | Read access to [Omni-Reason/Omni-Reason-1 on HF](https://huggingface.co/Omni-Reason/Omni-Reason-1); the runner downloads the model and selected example input |

HF supplies the complete component model: generation transformer, video VAE,
text encoder and connectors, tokenizer and sampling configuration.
**Both examples include their inputs; no benchmark download is required.**
S3 provides the same version through the [shared mirror instructions](README.md#use-the-s3-mirror).

The model includes a `NOTICE` and `licenses/` directory. LTX-derived components
and the Gemma text encoder keep their respective agreements; see
[component licenses](../docs/licenses.md). Keep these files when sharing a model.

Use a dedicated model environment. Downloading Data on CPU and training on
Trainium have their own dependencies; neither is required for this first run.

The default runner places the text encoder and generation transformer on the GPU
in separate stages. These short-sequence settings have run on a 48 GB L40S and
an RTX PRO 6000. Longer videos, higher resolutions and other devices may need
more resources. The initial download and model loading also add waiting time.

First [get the code](../docs/getting-started.md#get-the-code), then run from the
repository root on your GPU host:

```bash
python3.13 -m venv work/model-env
work/model-env/bin/pip install --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0+cu130 torchvision==0.26.0+cu130
work/model-env/bin/pip install -r model/cuda-requirements.txt
work/model-env/bin/pip install -e .
work/model-env/bin/pip check
work/model-env/bin/python model/run.py --doctor
```

The check reports installed dependencies and CUDA without loading weights or
downloading files. A pass confirms the runtime is available, not that every
resolution or duration will fit in memory.

If HF access is restricted, obtain access and sign in:

```bash
work/model-env/bin/hf auth login
```

## Generate the fixed example

```bash
work/model-env/bin/python model/run.py --example robot --output work/robot-output
```

The runner downloads missing files from a pinned HF revision, verifies sizes and
SHA-256, and generates the video. Assets are kept in `work/model-assets` for reuse.
After an interrupted download, repeat the command and retain the HF cache.

Defaults are 25 frames, 448 × 256 (width × height), 24 fps, 50 steps, CFG 1.5 and
seed 42. The input is resampled to 24 fps, truncated to the first 25 frames,
resized while preserving aspect ratio, and center-cropped. A longer source video
is therefore not processed in full by this command.

Optional flags: `--dry-run` previews inputs and settings; `--download-only`
prepares assets; `--assets /path/to/assets` selects an existing local set;
`--offline` prohibits downloads.

## Inspect the answer and use your own input

```text
work/robot-output/
├── sample_000.mp4          Generated video answer
└── inference-config.json  Input paths, instruction and inference parameters
```

Play the video: does the green overlay follow the robot, and do the background
and motion remain reasonable? A completed command establishes that the model
runs; task success requires inspecting its answer.

Use the same entry for your own input:

```bash
work/model-env/bin/python model/run.py \
  --source /path/to/input.mp4 --prompt "Your task instruction" \
  --output work/my-model-output
```

Use `--prompt-file instruction.txt` for a long UTF-8 instruction. Add
`--ref /path/to/reference.png` for an independent reference; repeat `--source`
or `--ref` for multiple inputs. Choose a new output directory for each run:
existing directories are not overwritten.

Defaults match the first example. Adjust `--frames`, `--bucket`, `--steps`,
`--cfg-scale` or `--seed` as needed. Frames must be 8n+1, such as 25 or 49.
The bucket is height then width, both multiples of 32. Changing these settings
changes the workload and output.

For reference-guided generation, try a custom *Big Buck Bunny* example:
colorize grayscale footage using its RGB first frame as the reference. This
licensed-film demonstration is separate from the Benchmark.

See the [reference-guided example](README.md#try-the-reference-example) for the input, reference and model answer.

The reference remains a still image while the input and generated answer play.
Example inputs have their own pinned HF revision and verified file identities;
updating a tutorial does not change the model weights or overwrite older inputs.
Run the same example:

```bash
work/model-env/bin/python model/run.py --example colorization --output work/colorization-output
```

Inspect color consistency, detail changes and motion; a successful run is not
a guarantee of task correctness. These examples help inspect inputs and behavior. For the paper's full generation
settings and judgments, see [paper experiments](../experiments/README.md).
To evaluate your own outputs, see the [evaluation guide](../benchmark/README.md).

## Select input and reference windows

Use the instruction to describe the operation, including future prediction.
Input and answer lengths can be selected separately:

```bash
work/model-env/bin/python model/run.py --backend cuda \
  --source /path/to/input.mp4 --source-start 24 --source-frames 25 \
  --frames 49 --prompt "Predict the next movement from this observation." \
  --output work/predicted-answer
```

The command observes 25 frames starting one second into the input and generates
49 frames. `--source-start` and `--reference-start` are integer 24-fps frame
indices. To select a video reference independently, add `--ref reference.mp4
--reference-start 48 --reference-frames 25`. Static references retain one frame.
Frame counts use `8n+1`; omitted source/reference lengths follow `--frames`.

The Python pipeline accepts `source_frames`, `source_start`, `reference_frames`
and `reference_start`. All conditions and the answer must fit the model's token
budget; at 256 × 448, 97 input + 97 output + 49 reference frames fill the largest
3,696-token bucket. Shared window validation and CUDA API plumbing have CPU
test coverage. This addition was hardware-tested on Trainium; it has not added
a new CUDA hardware acceptance or performance claim.

## Continue with your own workflows

### Use a model you trained

The [Trainium training workflow](../training/README.md) exports a component
model in the same format. Select it explicitly while keeping the same input
and generation options:

```bash
work/model-env/bin/python model/run.py --checkpoint work/exports/my-model \
  --source /path/to/input.mp4 --prompt "Your task instruction" \
  --output work/my-trained-answer
```

The runner verifies the export and its frozen components. It does not replace
your trained transformer with the published weights. The full-size Trainium
training, cold-resume and CUDA export path has been verified; see the training
guide for the tested setup and limits.

### Run multiple videos

Keep one Python pipeline loaded to avoid loading the model for every video:

```python
import torch
from omni_reason import OmniReasonPipeline

pipe = OmniReasonPipeline.from_pretrained(
    "Omni-Reason/Omni-Reason-1", torch_dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()
for index, video in enumerate(["input-a.mp4", "input-b.mp4"]):
    pipe("Your task instruction", sources=[video], output_dir=f"work/answer-{index}")
```

The Python API and CLI use the same pinned release and generation defaults.
Run these options from the repository root; the
[`omni-reason` command](../docs/cli.md) is for Platform and does not run the model locally.
You can select another HF revision explicitly. Consecutive requests with the
same instruction reuse its text encoding; each video is generated separately.
The pipeline retains up to four recently used exact instructions, so alternating
between recent tasks can reuse their encodings too. New or evicted instructions
are encoded again. Call `pipe.clear_prompt_cache()` after
modifying the text encoder or connectors.

`OmniReasonPipeline` uses Diffusers component save/load interfaces and implements
this model's video and reference conditioning; use the class provided here.
With sufficient GPU memory, use `pipe.to("cuda")` or the CLI's `--resident`.
Resident mode reserved about 55 GB in testing; use default offload on a 48 GB card.

## Troubleshooting

Run `work/model-env/bin/python model/run.py --doctor` before downloading weights.
For HF permission errors, check repository access; after an interrupted download,
repeat the same command. For insufficient memory, return to the default short
sequence and CPU offload. Keep the reported dependency versions when reproducing
an output.

For offline assets, use the [shared S3 mirror instructions](README.md#use-the-s3-mirror).
For repeated work and optional faster computation, see [performance](performance.md).
`python model/run.py` selects CUDA on hosts without Neuron devices; `--backend cuda` is explicit.
