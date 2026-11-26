# Omni-Reason-Bench

**“Evaluate your model on fixed visual tasks, then inspect task success and
output coverage.”**

Download samples with the [`omni-reason` command](../docs/cli.md) and score them with
`benchmark/evaluate.py` from this source, as below.

Bench provides fixed inputs and task definitions so models face the same
problems. You supply generated videos; the evaluation workflow records whether
each answer completes the requested task and which outputs are missing or unjudged.

Download and inspect samples on CPU. For new judgments, run the included
**GPT-as-Judge** pipeline with your own GPT API. Each task’s **Core** defines
success; [read the judging standard](judge/README.md#judging-standard).

<!-- media:data-robot-highlighting:start -->
<a href="https://platform.omni-reason.com/brand/data-robot-highlighting.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/data-robot-highlighting-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/data-robot-highlighting-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/data-robot-highlighting-dark.webp"><img src="../assets/showcase/data-robot-highlighting-light.webp" alt="Highlight the visible robot" width="100%"></picture></a>

[Media credits](../assets/CREDITS.md)

<!-- media:data-robot-highlighting:end -->

This preview pairs a fixed input with its dataset target. Supply your model's
own answer for evaluation; the target is not a generated prediction.

## Choose a set

| View | Tasks | Samples | Purpose |
| --- | ---: | ---: | --- |
| Mini | 170 | 170 | One predetermined Main sample per task; start here |
| Full / Main | 170 | 850 | Five fixed samples per task for the main comparison |
| Full / Transfer | 170 | 849 | Task types outside Omni-Reason-1's fine-tuning roster |

Main task types were used for Omni-Reason-1 fine-tuning, with separately prepared
evaluation samples. Transfer task types were excluded from that fine-tuning
roster; this does not describe the base model's upstream pretraining.

**Released Mini contains 170 samples.** The paper's 13-model table uses the
fixed 141-sample common subset. Select that subset explicitly when reproducing
the comparison. [Task catalog](../data/tasks.md).

## Download Mini and read a sample

Apply for the views and tasks you need on [Platform](https://platform.omni-reason.com/bench).
Install the command and sign in with the approved account:

```bash
python -m pip install "omni-reason>=1.1.0"
omni-reason login
```

Mini task packages total approximately 2.22 GB. Allow at least 6 GB free disk
for packages and extracted samples. Preview the complete set:

```bash
omni-reason benchmark check-access --split mini --all-tasks
omni-reason benchmark download --split mini --all-tasks --all-samples \
  --output work/benchmark-mini --max-bytes 3000000000
```

The preview reports 170 samples. Download, verify and extract them in one command,
then read two of them with the source toolkit, which needs FFmpeg:

```bash
omni-reason benchmark download --split mini --all-tasks --all-samples \
  --output work/benchmark-mini --max-bytes 3000000000 --execute
python toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_264
python toolkit/run.py read-sample work/benchmark-mini --task rv2v:Task_698
```

Download returns `status: PASS`. The reader returns the sample directory,
original instruction, media properties and required references.
[Understand the sample files](../data/format.md).

## Use Full or a small subset

Use the same downloader for every view:

| View | Output directory | Suggested byte budget | Free disk |
| --- | --- | ---: | ---: |
| `mini` | `work/benchmark-mini` | 3,000,000,000 | 6 GB |
| `full/main` | `work/benchmark-main` | 13,000,000,000 | 30 GB |
| `full/transfer` | `work/benchmark-transfer` | 9,000,000,000 | 22 GB |

For Full/Main, preview and then execute:

```bash
omni-reason benchmark download --split full/main --all-tasks --all-samples \
  --output work/benchmark-main --max-bytes 13000000000
omni-reason benchmark download --split full/main --all-tasks --all-samples \
  --output work/benchmark-main --max-bytes 13000000000 --execute
```

For Transfer, use `--split full/transfer`, `work/benchmark-transfer` and
`--max-bytes 9000000000`.

For a small integration trial, replace `--all-tasks` with repeated task keys:

```bash
omni-reason benchmark download --split mini \
  --task tv2v:Task_264 --task rv2v:Task_698 \
  --output work/benchmark-trial --max-bytes 1000000000 --execute
python benchmark/evaluate.py prepare --view mini \
  --task tv2v:Task_264 --task rv2v:Task_698 --output work/trial-benchmark.json
```

This creates a **two-task subset**, with a distinct benchmark identity. Its
results are not a complete Mini score. Complete Mini preparation is shown in
the [evaluation tutorial](evaluate.md).

## Generate outputs and evaluate

Pass Input, Prompt and required Reference to your model; keep Target for
evaluation. The evaluation manifest maps each real sample to an output filename.

Follow [evaluate your model](evaluate.md) to prepare that mapping, import output
videos, construct Judge inputs and produce a score with coverage information.
Full task success requires at least three sample passes; Mini uses one sample
per task. Missing, unsupported and unjudged outputs remain visible.

For existing paper videos and scores, use [paper resources](../experiments/README.md).

## Continue or troubleshoot a download

Repeating the same command resumes interrupted transfers and verifies/reuses
completed packages and extracted files. Keep the output and its hidden transfer
state together. A different existing file is preserved and reported as a conflict.

S3 `releases/v1.0.0/benchmark/<view>/` stores fixed sample indexes, task packages
and complete-view archives. The task downloader is the recommended entry;
existing archive manifests remain usable with the [download utilities](../docs/downloads.md).
For access or missing-resource errors, follow [support](../docs/access.md#troubleshooting).

## Files in this module

```text
benchmark/
├── README.md           Sets and downloads
├── evaluate.md         Model evaluation tutorial
├── evaluate.py         Prepare mappings, Judge inputs and result conversion
├── judge-input.md      Judge input format
├── task-splits.json    Fixed Main/Transfer task membership
├── indexes/            View definitions and Mini, Main and Transfer sample indexes
├── judge/              GPT-as-Judge runtime and task Core definitions
└── tests/              Adapter, identity and coverage checks
```

Downloads use the `omni-reason` command from PyPI; `python toolkit/run.py
read-sample` reads a downloaded sample. `judge/` owns the scoring runtime;
`evaluate.py` connects fixed samples and user outputs to that runtime.
