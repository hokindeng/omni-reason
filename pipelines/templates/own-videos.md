# Build a task from your own videos

**“Turn your own clips into a small, validated TV2V or RV2V dataset.”**

[Templates](README.md) · [Task interface](format.md)

## Start with a complete task on your own videos

The included [own-video task](own-video-task.py) implements two small, inspectable
transformations. Neither needs a model or cloud account.

| Route | Instruction | Reference | Correct Target |
| --- | --- | --- | --- |
| TV2V | Reverse the temporal order; preserve each frame's content | None | Input frames in reverse order |
| RV2V | Start at the frame shown in the reference | A PNG of the Input's first or last frame | Original or reversed order, selected by the Reference |

For RV2V, the same clip paired with its first frame and with its last frame has
two different correct outputs. This makes the role of the Reference observable.
The tutorial checks decoded frame correspondence; it does not train or evaluate
Omni-Reason-1.

### 1. Prepare your clips

Use at least five short MP4 clips you are entitled to process. For this teaching
implementation, each clip must have 2–120 frames, even width and height between
16 and 512 pixels, and a frame rate up to 60 fps. Use constant-frame-rate clips.
The writer re-encodes video and omits audio; original file bytes remain intact,
while the dataset records their identity. RV2V clips need visibly different first
and last frames, so a static clip is unsuitable for this particular task.

Create a workspace and put your clips in its `clips/` directory:

```bash
mkdir -p work/own-tv/clips
python3 toolkit/run.py doctor
```

For example, your files might be `clips/clip-001.mp4` through `clip-020.mp4`.
Provide the full intended input list now, even though the first run will use only
five clips. This keeps the input identity stable when you later increase the count.

Bind the clips to the ready-to-run task:

```bash
python3 pipelines/templates/prepare-own-videos.py \
  --workspace work/own-tv --modality tv2v \
  --dataset my-recorded-clips \
  --origin "Clips recorded by me; permitted for this development task."
```

Replace the collection name and origin with your actual source information.
The command creates `task.py`, `config.json` and `inputs.json`; it does not copy
or modify your media, download anything, or execute generation. Review
`inputs.json` before proceeding. Every clip has its own source ID and provenance.

For **RV2V**, create `work/own-rv/clips/` and `work/own-rv/references/`, place
your clips there, and provide a matching `references/<clip-name>.png` for each.
The PNG must be an exact first or last frame, at the original dimensions. These
commands illustrate the two choices for one clip; choose one output per clip:

```bash
# First frame: the Target should retain the original temporal order.
ffmpeg -v error -n -i work/own-rv/clips/clip-001.mp4 \
  -frames:v 1 work/own-rv/references/clip-001.png

# Last frame, shown here for a different clip: the Target should reverse order.
ffmpeg -v error -n -i work/own-rv/clips/clip-002.mp4 \
  -vf reverse -frames:v 1 work/own-rv/references/clip-002.png
```

Repeat for the remaining clips, then prepare the RV2V configuration:

```bash
python3 pipelines/templates/prepare-own-videos.py \
  --workspace work/own-rv --modality rv2v \
  --dataset my-recorded-clips \
  --origin "Clips recorded by me; reference PNGs extracted from the declared clips."
```

The examples below use `work/own-tv`. Replace it with `work/own-rv` to follow
the same workflow with references.

### 2. Plan, then generate five samples

```bash
python3 toolkit/run.py plan work/own-tv/config.json
python3 toolkit/run.py run work/own-tv/config.json
python3 toolkit/run.py run work/own-tv/config.json --validate-only
python3 toolkit/run.py read-sample work/own-tv/data --first
```

The plan should report `PLAN_ONLY`, five requested samples, your declared input
count, available tools and the output path. Planning reads and fingerprints the
declared inputs but does not import task code, generate media or contact a service.

The generation result should report five samples, with structural and semantic
checks passing. A sample contains:

```text
data/
  dataset.json
  index.jsonl
  samples/<sample-id>/
    input_video.mp4
    prompt.txt
    target_video.mp4
    metadata.json
    reference/start.png       # RV2V only
```

The sample reader reports the actual instruction, source identity and media
properties. The dataset uses the `omni-reason-dev/0.1` development profile.

### 3. Inspect meaning as well as files

```bash
python3 toolkit/run.py preview work/own-tv/data --output work/own-tv/preview
python3 toolkit/run.py inspect work/own-tv/data --limit 2
```

Open `work/own-tv/preview/index.html`. Play Input and Target from beginning to
end. In TV2V, the Target must start where the Input ends, with the same scene and
motion running backward. In RV2V, the Target must begin at the Reference, and
changing to the opposite endpoint must change the correct direction.

The semantic checker derives the expected direction from the **saved Input and
Reference**, then compares every decoded Target frame with its corresponding Input
frame. It allows a small difference from MP4 compression. It rejects unrelated
references, ambiguous endpoints, altered instructions and incorrect temporal
order. A machine pass establishes those checks; it does not record a human's
visual review. Note your own observations before expanding the dataset.

### 4. Extend and resume

If you initially declared twenty clips, edit only `count` in `config.json`
from `5` to `20`, then rerun:

```bash
python3 toolkit/run.py run work/own-tv/config.json
python3 toolkit/run.py run work/own-tv/config.json --validate-only
```

The first run creates fifteen additional samples and reuses the original five.
Repeating the command checks and reuses all twenty. It does not silently replace
completed samples. To restore a missing output file under otherwise identical
inputs, code and configuration, use:

```bash
python3 toolkit/run.py run work/own-tv/config.json --resume-incomplete
```

Recovery compares surviving bytes before filling missing files. An altered
existing file is a conflict, not a recovery opportunity. Changing task code,
parameters, source bytes, the declared input list or the encoder identity needs
a new output directory. In particular, adding input records after the first run
changes the input identity; declare the intended collection before starting.

### 5. Export and read back

```bash
python3 toolkit/run.py export work/own-tv/data --format tar --output work/own-tv/data.tar
python3 tools/extract_release.py work/own-tv/data.tar --output work/own-tv/readback
python3 toolkit/run.py read-sample work/own-tv/readback --first
```

Copy `config.json` to `readback-config.json` in the same task directory and change
only `output` to `readback`. Then validate with the same task and source inputs:

```bash
python3 toolkit/run.py run work/own-tv/readback-config.json --validate-only
```

Keep task code, configuration and the source manifest with your exported data
when another user needs to reproduce generation. The TAR contains the dataset
and sample media; it does not bundle your original source collection or task code.

## When something fails

| Symptom | What to check |
| --- | --- |
| Missing clips or references | Match each clip stem with its PNG; keep paths inside the manifest directory |
| Requested count exceeds records | Lower the count or prepare a new dataset with the intended complete input list |
| Reference is ambiguous or unrelated | Choose a visibly changing clip and export its exact first or last frame |
| Semantic correspondence failure | Inspect the actual clips; confirm the requested transform and supported media properties |
| Existing-file or configuration conflict | Preserve the existing dataset and choose a new output directory |
| Missing output file only | Use `--resume-incomplete` with unchanged source, config, code and encoder |

New development samples do not acquire a historical production commit or become
frozen benchmark examples. See [format compatibility](../../docs/delivery.md)
for reading existing formal data without rewriting it.
