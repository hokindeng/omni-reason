# Your first Omni-Reason dataset

The [template quickstart](../pipelines/templates/README.md#run-your-first-task)
is the maintained first-run tutorial: create a task, generate five samples,
validate them and open a preview. It runs on CPU without a dataset, model or
cloud account.

## Prerequisites

Use Python 3.10+ and FFmpeg/ffprobe. On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

On macOS, `brew install ffmpeg` supplies the media tools.
Clone the repository as shown in [Getting started](getting-started.md), then run
the tutorial commands from its root.

For real input clips, continue with the
[own-video tutorial](../pipelines/templates/own-videos.md).
For existing released samples, use [Data](../data/README.md) or
[Benchmark](../benchmark/README.md).

## Troubleshooting

- If `python3 toolkit/run.py` cannot find its modules, run it from the checkout root.
- If FFmpeg/libx264 is missing, install the system package and run `python3 toolkit/run.py doctor`.
- If configuration or existing-file identity conflicts, use a new output directory.
  The template guide explains recovery for missing files in an unchanged dataset.
