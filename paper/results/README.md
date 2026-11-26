# Reproduce the paper results

**“Reproduce the paper’s reported numbers on CPU from saved judgments and measurements.”**

Start with the [comparison tables](tables.md) if you only want to read the results.
Main, Mini and Transfer each have one complete table. Main and Mini include all
nine capability rates; Transfer includes overall performance and sample coverage.
Scroll horizontally to compare the full row within one setting.
The [homepage ranking](../../README.md#omni-reason-1-leads-on-omni-reason-bench)
orders all nine Main models by passed tasks on the same 0–170 scale.
Mini compares with its strongest evaluated baseline; Transfer compares with
LTX-2.3 Base without fine-tuning.

## Run the reproduction

Use Python 3.10+ on a CPU. From the repository root, install the S3 download
dependency in your active environment:

```bash
python3 -m pip install boto3
python3 paper/results/reproduce.py --output work/paper-results --profile omni-release
```

Obtain [S3 access](../../docs/access.md) first. Replace `omni-release` with your
granted profile, or omit `--profile` on an authorized EC2 role.

The command downloads about **8 MB**, verifies the archive and every numerical
input, and recomputes the results. It uses no GPU, model weights or online Judge.
Inputs and outputs stay under the chosen directory; the checkout is unchanged.

## Read the output

```text
work/paper-results/
├── results.md       Readable Main, Mini and Transfer tables
├── results.json     Full aggregates, including the additional experiments
├── inputs/          Verified numerical inputs
├── downloads/       Reusable results archive
└── download.json    Exact archive identity
```

Success reports `PASS_OFFLINE_NUMERIC_AGGREGATION` and the paths to both reports.
Omni-Reason-1 has **101/170 Main task passes**, **16/170 Transfer task passes**
and **84/141 common Mini sample passes**.

The 25 bound inputs also cover 29 training runs, five data-scale points,
validation loss, target consistency and external-benchmark measurements.
`results.json` retains these aggregates and their coverage.

## Repeat or work offline

Repeat the same command to reuse verified files. Interrupted S3 downloads can
continue; conflicting existing files are preserved. Choose a new output
directory if you change inputs or the reproduction code.

To use an archive you already downloaded:

```bash
python3 paper/results/reproduce.py --archive work/paper-results/downloads/paper-results.tar.gz \
  --output work/paper-results-offline
```

The accepted archive identity is maintained in
[`source-resources.json`](../../tools/release/source-resources.json). Its matching S3 entry is
`s3://omni-reason-1/releases/v1.0.0/results/download.json`.

For analysis of an already prepared input tree, use the aggregation code directly:

```bash
python3 paper/results/recompute.py \
  --data-root work/paper-results/inputs/paper/results --output work/recomputed.json
```

## What this verifies

This reproduces aggregation of saved judgments and scalar measurements.
It does not regenerate videos, call a Judge, rescore pixels or retrain models.
Unsupported, missing and unjudged outcomes retain their original status and
denominator; saved confidence intervals are retained rather than resampled.

The checked-in `recomputed.json`, `summary.json` and [tables](tables.md) are
generated views of the same verified inputs. They are not separate measurements.
The homepage highlights **101 passed Main tasks** in the complete Main ranking.
Mini identifies its strongest evaluated baseline; Transfer compares with the base model.
The [recorded-output guide](../inference/README.md) connects videos to sample
identities; [experiment settings](../experiments/README.md) explain the comparison.

For code changes, `test_reproduce.py` checks archive and output protection.
It also checks that the included inputs and their explanatory README match
`manifest.json`, so documentation edits preserve a runnable numerical package.
`test_recompute.py` checks numerical identities and negative cases after the
optional inputs have been restored. These checks do not call an online Judge.
