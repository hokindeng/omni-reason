# GPT-as-Judge

**“Use GPT to assess whether a generated video accomplishes the task’s Core.”**

Each task has a **Core**: a short definition of the visual operation that counts
as success. Find it in the task’s implementation README through the
[340-task catalog](../../data/tasks.md). The runtime loads the corresponding
definition by task ID and judges it against the sample’s instruction and inputs.

Run the Judge on your own machine with your configured API provider. The project
provides the evaluation pipeline; API access is supplied by the user.

## Judging standard

- **Pass:** the output achieves the Core’s main outcome to a useful, mostly
  complete extent. Small artifacts and secondary imperfections are tolerated.
- **Fail:** the Core operation is absent, wrong or substantially incomplete.
  Leaving the input unchanged does not satisfy a task that requires a change.
- **Insufficient evidence:** required evidence is missing or the Core cannot be
  meaningfully applied to the sample. This is neither Pass nor Fail.

The instruction and inputs identify the requested objects, text, direction and
other sample-specific parameters. They do not add requirements beyond the Core.
Target/GT is optional supporting evidence: a valid answer can differ from it,
and resemblance to GT alone does not establish success.

Resolution, frame rate and differences caused solely by resampling are exempt.
Object identity, requested text, meaningful counts, action order and causal
relationships still matter. Dataset-production checks in task READMEs verify
the pipeline; they do not add scoring criteria to GPT-as-Judge.

## Install and validate offline

Use Python 3.11+ in a separate environment. From the repository root:

```bash
python3 -m venv work/judge-env
work/judge-env/bin/pip install ./benchmark/judge ./benchmark/judge/plugins/core
work/judge-env/bin/pip check
work/judge-env/bin/videoeval --help
work/judge-env/bin/python benchmark/judge/tests/test_offline.py -v
```

Prepare a JSONL dataset with one object per sample. Each row needs `task_id`,
`sample_id`, `prompt` and `output`; supply `input`, `reference` and `target` when
required as evaluation evidence. Use the schema and example in
[the input reference](../judge-input.md).

```bash
work/judge-env/bin/videoeval validate work/judge-input.jsonl
```

Validation checks schema without an API or Docker. It does not establish that
the evidence is sufficient or that the output passes the task.

## Run fresh judgments

Fresh scoring uses your configured API provider and Docker/runtime. Set
`OPENAI_API_KEY` on the host that schedules the run. Keep it out of the Docker
runtime, dataset and run files. When using an OpenAI-compatible provider with
its own endpoint, configure `OPENAI_BASE_URL` on that host as well. Inspect
`videoeval run --help` for provider/runtime options. Build the supplied runtime
image in an environment with Docker:

```bash
work/judge-env/bin/videoeval install
```

For released benchmark samples, the [evaluation tutorial](../evaluate.md)
prepares the JSONL from actual samples and imported videos, preserving their
identities and hashes. Then run:

```bash
work/judge-env/bin/videoeval run work/judge-input.jsonl \
  --model YOUR_JUDGE_MODEL --reasoning-effort high \
  --output work/judge-run
```

`YOUR_JUDGE_MODEL` is your provider's model identifier. Comparing with paper
scores requires matching the recorded model/protocol/configuration, not merely
selecting another model with the same reasoning-effort label. The paper used
`global.openai.gpt-6-astra`; provider availability and account setup are external
requirements. Keep credentials in your provider's normal environment/configuration.

Use `videoeval status`, `report` and `export` with their `--help` instructions
to inspect the run:

```bash
work/judge-env/bin/videoeval status work/judge-run
work/judge-env/bin/videoeval report work/judge-run
work/judge-env/bin/videoeval export work/judge-run
```

`results.jsonl` is a per-sample Judge export. The Judge's own report summarizes
the submitted jobs; it does not by itself restore missing benchmark outputs or
apply the paper's Full task denominator. Follow
[conversion and aggregation](../evaluate.md#5-convert-aggregate-and-inspect)
to obtain the benchmark report. Keep the full run folder: conversion checks
`run.json`, `state.sqlite`, instruction/task snapshots and staged media hashes.

Completed jobs contain either a binary Pass/Fail or insufficient evidence.
Failed jobs are execution errors; Pending/Running jobs remain unjudged. Use
`videoeval resume work/judge-run --retry-failed` after fixing an eligible runtime
error. Completed jobs are retained; human-review blocks are not automatically
retried. Export again after completion and use new conversion filenames.
For offline paper-number reproduction, use [saved results](../../paper/results/README.md).
