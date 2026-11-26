# Inspect recorded model outputs

**“Download and compare the paper’s recorded model answers, starting with one task and its matching input.”**

The collection includes Omni-Reason-1 and the other evaluated models, with
matching sample identities and original instructions.

## Choose a collection

| Collection | Coverage | S3 path below `releases/v1.0.0/inference/` |
| --- | --- | --- |
| Full / Main | 9 models; 850 fixed benchmark samples | `full/main/<model>/` |
| Full / Transfer | 2 models; 827 outputs each from 849 source samples | `full/transfer/<model>/` |
| Common Mini comparison | 13 models × 141 common samples | `mini/<model>/` |
| Other recorded experiments | Training progression, data scaling, external benchmarks and 83 additional closed-model Mini outputs | [Group catalog](catalog.md) |

Benchmark Mini contains **170** samples. The **141** outputs here belong to the
paper's fixed common comparison. The other 29 tasks are outside this view.
Transfer gaps remain missing; no replacement video is synthesized.

## Download one model and task

These recordings need AWS permission from us: Platform accounts and Data or Benchmark
approvals do not open them, and the `omni-reason` command does not provide them.
Ask at hokind@andrew.cmu.edu with the models and tasks you need.

Use Python 3.11+, boto3 and your granted [S3 access](../../docs/access.md).
Run from the repository root. Replace `omni-release` with your profile;
omit `--profile` on an authorized EC2 role.

List models, then find a task:

```bash
python3 toolkit/run.py outputs --split mini --profile omni-release
python3 toolkit/run.py outputs --split mini --model omni-reason-1 \
  --search robot --profile omni-release
```

Preview the selection, then download it:

```bash
python3 toolkit/run.py download-outputs --split mini --model omni-reason-1 \
  --task tv2v:Task_264 --output work/selected-outputs --profile omni-release
python3 toolkit/run.py download-outputs --split mini --model omni-reason-1 \
  --task tv2v:Task_264 --output work/selected-outputs --profile omni-release --execute
```

Only `--execute` transfers video packages. The task package contains this
model's outputs for this task, without unrelated tasks.

```text
work/selected-outputs/inference/mini/omni-reason-1/tv2v/Task_264/
├── samples.json           Output, benchmark identity and file checksums
└── 000001/output.mp4      The recorded robot-highlighting answer
```

Success reports `PASS` with coverage and output paths. Read the instruction
before judging the video. To get the matching input and target:

```bash
omni-reason benchmark download --split mini --task tv2v:Task_264 \
  --output work/selected-benchmark --execute
python3 toolkit/run.py read-sample work/selected-benchmark --task tv2v:Task_264
```

The reader reports the actual sample directory. Compare Input, Prompt, any
Reference, the recorded output and Target. Target is evaluation data, not a
model-generated answer.

## Compare more models or tasks

Repeat `--model` and `--task` to compare a selection. Choose
`--split full/main` or `--split full/transfer` for Full. Use `--all-tasks`
only when you want the entire chosen model/view, and preview the byte budget.

Repeating a download resumes interrupted transfers and reuses verified files.
Keep the `.omni-*` state directories. Conflicting files are preserved and
reported; a missing-only selection downloads no video.

<details>
<summary>Download a complete experiment group</summary>

Progression, scaling, external benchmarks and additional Mini outputs use
group downloads. Choose the exact group from the [catalog](catalog.md).
This complete Mini example uses the same format:

```bash
mkdir -p work/manifests
aws s3 cp s3://omni-reason-1/releases/v1.0.0/inference/mini/omni-reason-1/download.json \
  work/manifests/omni-mini-download.json --profile omni-release
aws s3 cp s3://omni-reason-1/releases/v1.0.0/inference/mini/omni-reason-1/samples.jsonl \
  work/manifests/omni-mini-samples.jsonl --profile omni-release
python3 toolkit/run.py fetch work/manifests/omni-mini-download.json \
  --output work/omni-mini-shards --profile omni-release --max-bytes 1000000000 --dry-run
python3 toolkit/run.py fetch work/manifests/omni-mini-download.json \
  --output work/omni-mini-shards --profile omni-release --max-bytes 1000000000
python3 tools/extract_release.py work/omni-mini-shards --output work/omni-mini-outputs
```

Expected: 141 videos. The robot answer is
`work/omni-mini-outputs/tv2v/Task_264/000001/output.mp4`.
The group's `samples.jsonl` binds members to identities, sizes and hashes.
Other groups need their own manifests and sufficient byte budgets.

</details>

## Interpret the records

Join task outputs and judgments by **task key + evaluation sample ID**,
never by sample ID alone. External benchmarks use their original `case_id`.
Canonical Full views can reference the same shards as progression/scaling
experiments; Mini convenience copies are not additional experiments.

Historical closed-model Mini records lack the original input ID.
`source_sample_id` remains null; `benchmark_source_sample_id` records a join
by task and evaluation ID, not fresh proof of the bytes sent to the provider.

Use each experiment's own configuration. Main used 50 steps and CFG 1.5;
external benchmarks used paired 30-step, CFG 3 generation. See
[experiment settings](../experiments/README.md) and [numerical results](../results/README.md).
