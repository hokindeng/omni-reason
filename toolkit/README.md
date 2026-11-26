# Omni-Reason data toolkit

**“Create, read, validate, inspect and export video-to-video task data on CPU.”**

The toolkit
runs on a CPU with Python 3.11+ and FFmpeg/ffprobe (`libx264`); its core uses the
Python standard library.

Data and Benchmark samples are downloaded with the separate
[`omni-reason` command](../docs/cli.md). Task construction uses this source and the templates below.

**Start at the repository root:**

```bash
python3 toolkit/run.py doctor
python3 toolkit/run.py generate --example rv2v --count 5 --output work/demo-rv
python3 toolkit/run.py validate work/demo-rv --semantic --example rv2v
python3 toolkit/run.py preview work/demo-rv --output work/demo-preview
```

Open `work/demo-preview/index.html` to compare the five samples' Input, Reference
and Target videos. For your own material, continue with the
[task template](../pipelines/templates/README.md).

## Commands

| Workflow | Commands |
| --- | --- |
| Create a new task | `init-task`, `plan`, `run` |
| Generate teaching examples | `generate` |
| Validate and inspect | `validate`, `preview`, `inspect`, `read-sample` |
| Preserve or export data | `copy-sample`, `export`, `write-metadata` |
| Browse/download selected Data, Benchmark or model-output tasks | `tasks`, `download` |
| Recorded model outputs (AWS permission needed) | `outputs`, `download-outputs` |
| Transfer selected files | `download-index`, `fetch` |
| Evaluate existing outputs | `prepare-eval`, `import-outputs`, `recompute-core`, `report` |

Data and Benchmark samples are downloaded with the [`omni-reason` command](../docs/cli.md).
Use `python3 toolkit/run.py --help` for the complete toolkit command list and
`python3 toolkit/run.py COMMAND --help` for options.

Recorded outputs and release files on S3 need boto3 and the `omni-reason` package
(`python -m pip install boto3 "omni-reason~=1.1.0"`) and AWS permission; see the
[access guide](../docs/access.md). `download-outputs` previews by default and requires
`--execute`. `fetch` and `download-outputs` share version-bound, resumable S3 transfers;
neither overwrites conflicting user files.

For recorded outputs use `download-outputs --model MODEL --task tv2v:Task_264`
and `--split mini`, `full/main` or `full/transfer`. Model and task flags are
repeatable. Listing (`outputs`) without a model lists the available models.
Each selected package contains only one model/task pair; coverage reports retain
missing outputs. See the [recorded-output guide](../experiments/inference/README.md).

## Formats and guarantees

For downloaded research data, use `python3 toolkit/run.py read-sample DATA_DIRECTORY --first`.
To select a task from a benchmark, use `--task tv2v:Task_152` instead of `--first`.
The reader reports the selected sample directory, original instruction and
validation details. Existing direct sample-path reads remain supported.
Sample search rejects symbolic links, including broken links, and reports a
damaged selected sample instead of silently skipping it.

The reader supports TV2V Metadata 1.1/1.2, RV2V Metadata 1.0 and the development
profile `omni-reason-dev/0.1`. It preserves historical sample bytes and rejects
unknown formats. New tasks use the development profile, which records task,
source and configuration identities without claiming a historical production run.

Completed samples are reused after validation. Increasing a count preserves the
first samples; changed inputs/code/configuration require a new output directory.
Structural validation checks files, media properties and identities. Semantic
checks inspect the actual task behavior; review the clips as well.

Use [transfer and evaluation interfaces](../docs/delivery.md) for exact schemas,
[validation](../docs/validation.md) for checks, and [acceptance](../docs/acceptance.md)
for tested scope. The paper-task implementations are in [pipelines/tasks](../pipelines/tasks/README.md).

The toolkit uses [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md)
for method/component attribution.
