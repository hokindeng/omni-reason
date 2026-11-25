# Evaluate your model

**“Match generated videos to fixed samples, judge task completion, and inspect both scores and coverage.”**

Evaluate the videos produced by your model against the fixed task instructions.
The workflow below gives you three inspectable artifacts: a sample-to-output
record, the Judge's per-sample evidence, and an HTML report with scores **and
coverage**. To reproduce the paper's existing numbers without generating or
judging new videos, use [saved-result reproduction](../paper/results/README.md).

Run GPT-as-Judge with your own GPT API access. Each task’s **Core** defines the
operation being assessed; [read the judging standard](judge/README.md#judging-standard).
Downloading the benchmark does not require a Judge API.

## 1. Choose the benchmark

First [download and extract the benchmark](README.md). This guide starts
with all 170 Mini samples in `work/benchmark-mini`. Run from the repository
root in the environment from [setup](../docs/access.md#prepare-the-environment):

```bash
python benchmark/evaluate.py prepare --view mini \
  --output work/benchmark.json
```

The command reports 170 tasks and 170 samples. It uses the fixed sample map
shipped with this repository; it does not choose samples based on model outputs.

| Comparison | Manifest preparation | Report denominator |
| --- | --- | --- |
| Mini (complete set) | Command above | 170 fixed samples, one per task |
| Paper common Mini | Add `--common-mini`, use a separate output file | 141 fixed common samples |
| Full / Main | `--view full/main --profile omni-release` | 170 tasks, 850 samples |
| Full / Transfer | `--view full/transfer --profile omni-release` | 170 tasks, 849 samples |

For Full, the preparation command obtains the small matching index automatically:

```bash
python benchmark/evaluate.py prepare --view full/main --profile omni-release \
  --output work/benchmark-main.json
python benchmark/evaluate.py prepare --view full/transfer --profile omni-release \
  --output work/benchmark-transfer.json
```

Use the corresponding manifest and downloaded data directory in the following
steps. Preparation checks the index hash, fixed task roster and sample slots.
Existing offline indexes remain supported with `--samples` and
`--release-manifest` supplied together.

For the two-task trial in the download guide, pass the same two `--task` flags
to `prepare`, and use `work/trial-benchmark.json` with
`work/benchmark-trial` throughout. The resulting subset identity is distinct
from complete Mini and cannot be reported as the full benchmark score.


### Paper protocol

A Full task passes when at least three of its fixed samples receive `Pass`.
Main and Transfer each retain a denominator of 170 tasks. Mini uses one fixed
sample per task; the paper's 13-model comparison uses the explicitly selected
141-sample common subset of the 170-sample Mini.

The paper uses **GPT-as-Judge**, with fixed instructions and task Core definitions.
Matching a paper comparison also requires the recorded GPT model and configuration.

Missing outputs, unsupported inputs, insufficient evidence and execution errors
keep separate statuses. They do not become ordinary scored `Fail` labels or
remove tasks from the denominator. Transfer has 849 source samples; the two
reported models each have 827 generated outputs and 22 unsupported source
samples. The absent nominal 850th source slot is a separate source condition.

## 2. Generate and match your outputs

Use each sample's Input, Prompt and declared Reference assets for generation.
**Keep Target out of model inputs.** Target is available to the evaluation
workflow as evidence.

The benchmark manifest's `sample_map` connects each task-local evaluation ID
to its actual downloaded sample directory. The evaluation ID `000001` is not
the long source sample directory name. For Mini and Full, save generated videos
using this layout:

```text
work/my-outputs/
  tv2v-Task_152/000001.mp4
  rv2v-Task_698/000001.mp4
  ...
```

Full adds `000002.mp4` through `000005.mp4` where the selected task has those
slots. The task prefix prevents different tasks' `000001` outputs from colliding.
For custom datasets whose sample IDs are globally unique, the importer uses
`<sample_id>.mp4` directly.

Import your actual generated files:

```bash
python toolkit/run.py import-outputs work/benchmark.json --directory work/my-outputs \
  --model my-model --run trial-1 --output work/import.json
```

The importer probes each video and records its SHA256. Absent files are
`missing`. To distinguish unsupported cases or generation failures, supply
`--status-file work/output-status.json`, for example:

```json
{"rv2v:Task_698/000001": "unsupported"}
```

Other non-generated states are `source_missing` and `generation_failure`.
Do not place a video and a non-generated status under the same identity.
Review the import's coverage before paying for a Judge run.

## 3. Prepare the Judge's actual inputs

Build the JSONL and its binding record from the imported videos and downloaded
samples:

```bash
python benchmark/evaluate.py input \
  --benchmark work/benchmark.json --imports work/import.json \
  --data-root work/benchmark-mini --outputs work/my-outputs \
  --output work/judge-input.jsonl --binding work/judge-binding.json
```

This checks task/source identities and verifies that videos have not changed
since import. Each generated sample gets its original instruction, Input,
Reference when present, Target and model output. Only generated outputs enter
the Judge queue; all other statuses remain in the import record.

The JSONL contains absolute local paths. Run the Judge on the same machine;
if you move the data, regenerate the input and binding in a new output location.
Retain `work/judge-binding.json`: it connects this benchmark, model/run,
input evidence, task definitions and generated-video hashes.

## 4. Run GPT-as-Judge

Use Python 3.11+ for the Judge's separate environment, Docker, and your own
configured API provider. Follow [Judge installation](judge/README.md),
including the scheduler host's `OPENAI_API_KEY` and, for a custom provider,
`OPENAI_BASE_URL`. Keep credentials outside the Docker runtime and data files.
Then validate and run:

```bash
work/judge-env/bin/videoeval validate work/judge-input.jsonl
work/judge-env/bin/videoeval run work/judge-input.jsonl \
  --model YOUR_JUDGE_MODEL --reasoning-effort high \
  --output work/judge-run
work/judge-env/bin/videoeval status work/judge-run
work/judge-env/bin/videoeval export work/judge-run
```

Replace `YOUR_JUDGE_MODEL` with your provider's identifier. The recorded paper
Judge model is `global.openai.gpt-6-astra`; a different model is a new evaluation
configuration. Keep credentials in your provider's normal configuration, never
in datasets or repository files.

The run folder retains configuration, task/instruction snapshots, per-sample
media hashes, evidence traces and `results.jsonl`. Schema validation alone does
not score a video. Inspect failures before retrying; the Judge's
`resume --retry-failed` preserves completed jobs and does not override requests
for human review. Export again after a resumed run finishes.

## 5. Convert, aggregate and inspect

Convert the Judge export to the toolkit's aggregation format:

```bash
python benchmark/evaluate.py convert \
  --benchmark work/benchmark.json --imports work/import.json \
  --judge-run work/judge-run --binding work/judge-binding.json \
  --output work/judgments.jsonl
python toolkit/run.py recompute-core work/benchmark.json \
  --judgments work/judgments.jsonl --imports work/import.json \
  --output work/core-result.json
python toolkit/run.py report work/core-result.json --output work/core-report.html
```

Open `work/core-report.html`. Check the pass count, denominator and coverage
together. The conversion receipt beside the JSONL lists pending jobs and
failures that occurred before media staging.

| State | Meaning in the final report |
| --- | --- |
| `Pass` / `Fail` | A completed GPT-as-Judge decision against the task Core |
| `insufficient_evidence` | The Judge could not establish the task outcome |
| `execution_failure` | The Judge job failed; this is not a binary task decision |
| `missing`, `unsupported`, `source_missing`, `generation_failure` | No generated video entered judging |
| `unjudged` | A generated video has no finished judgment yet |

Conversion verifies the run's protocol snapshots and input evidence, then
matches the **staged output hash** to the imported video for every completed
judgment. It rejects duplicate or foreign identities, stale exports, conflicting
states and changed media. Pending/running jobs remain unjudged.

Use new filenames for a new import, updated export conversion or recomputation;
these tools preserve existing artifacts and reject conflicting overwrites.
If every generated job is still pending, conversion produces no scored rows.
With the bound import supplied, aggregation still reports their unjudged
coverage. This is an incomplete evaluation, not a measured zero-success result.

## Custom tasks and troubleshooting

For a toolkit-created dataset, `python toolkit/run.py prepare-eval DATA_ROOT --output
work/benchmark.json` prepares a declared development subset; it does not select
the paper benchmark. Use a reviewed task-core pack containing your task keys,
pass it to both `benchmark/evaluate.py input --core-pack` and the Judge's
`--protocol-option pack=...`, and report this as a custom evaluation.

- **Wrong/missing output identity:** use the evaluation IDs in the manifest, not
  source-directory names, and retain task prefixes when IDs repeat.
- **Output changed after import:** create a new import and binding for the
  changed videos, then judge them in a new run.
- **Judging-input mismatch:** use the same task pack and instructions for
  preparation and judging. Conversion rejects mismatched definitions or runs.
- **Stale export:** wait for the current run operation to finish, export again,
  then convert to a new output filename.
- **API or Docker error:** inspect the Judge run's error/evidence, fix the
  environment and resume eligible failed jobs. Never relabel errors as Fail.

For exact file interfaces, see [Judge inputs](judge-input.md) and
[aggregation schemas](../docs/delivery.md#existing-outputs-and-core-judgments).
