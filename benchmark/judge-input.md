# GPT-as-Judge input reference

For Mini or Full, use the [evaluation tutorial](evaluate.md) to generate this
file from the fixed sample map and your imported outputs. The adapter also saves
a binding record used when converting results. Hand-writing JSONL is useful for
custom integrations; schema validation alone does not bind it to a benchmark or
verify media identities.

The Judge reads JSONL or a JSON array. Each row requires `task_id`, `sample_id`,
`prompt` and `output`. Use the exact benchmark task key, such as `tv2v:Task_1`,
to select its Task Core. The Core defines success; the prompt and inputs bind
it to the current sample. See the [judging standard](judge/README.md#judging-standard).
A minimal shape is:

```json
{"task_id":"tv2v:Task_1","sample_id":"000001","prompt":"The task's original instruction","input":"samples/000001/input_video.mp4","target":"samples/000001/target_video.mp4","output":"outputs/000001.mp4"}
```

This is a schema example, not a scored observation. Replace the instruction and
paths with the actual sample. Paths resolve relative to the dataset file's
directory. A media field accepts a path string, an array of paths, or an object
with `uri`. RV2V can add `"reference":["samples/000001/reference/image.png"]`.
Local paths and explicit `s3://bucket/key` media are supported; direct S3 staging
requires the Judge's optional boto3 dependency and access to those objects.

Task/sample identity pairs must be unique. Use the evaluation slot ID (for
example `000001`) from the fixed sample map; keep its long `source_sample_id` for
locating the original data. The same slot ID may occur in different tasks.
`target` and the legacy `ground_truth`
alias must agree if both are supplied. Extra dataset fields are not passed to the
Judge as hidden labels. Input, reference and target fields are schema-optional,
but the actual task and protocol determine the evidence needed for a valid judgment.

From the repository root, after [installing the Judge](judge/README.md):

```bash
work/judge-env/bin/videoeval validate work/judge-input.jsonl
```

The command reports sample/task counts without scoring or calling an API.
Continue with [fresh judging](judge/README.md#run-fresh-judgments) only after
checking identities and media evidence. The toolkit's output-import/reducer schema
is documented separately in [evaluation](evaluate.md).

## Result conversion

The adapter-generated input uses absolute local paths and snapshots the exact
rows in `judge-binding.json`. Use that binding with the completed run directory;
the converter checks the actual dataset stored by the Judge and the staged output
SHA256, rather than attaching an import hash to an unrelated verdict. Keep the
run directory, not only `results.jsonl`, when moving evaluation records.

The runtime's `Completed` state contains `evaluation.state` and `verdict`.
`judged` requires Pass/Fail; `insufficient_evidence` requires a null verdict.
`Failed` becomes `execution_failure`, while Pending/Running is left unjudged.
Non-generated sample statuses come from the output import and never become
scored decisions. See the [state table](evaluate.md#5-convert-aggregate-and-inspect).
