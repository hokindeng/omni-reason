# Read, transfer and evaluate data

These commands use Python's standard library. Video checks use the user's
installed FFmpeg/ffprobe. They make no model or Judge API calls.

Run commands from the repository root. For a guided workflow, start with
[data](../data/README.md), [benchmark](../benchmark/README.md) or [evaluation](../benchmark/evaluate.md).

## Existing formal samples

```sh
python3 toolkit/run.py read-sample /path/to/Task_123_example_000000001
python3 toolkit/run.py read-sample work/final-task-152 --first
python3 toolkit/run.py read-sample work/benchmark-mini --task tv2v:Task_152
python3 toolkit/run.py copy-sample /path/to/Task_123_example_000000001 --output work/copied
```

Supported profiles: TV2V1.1/1.2, RV2V1.0 and `omni-reason-dev/0.1`.
Use `--first` to select the first sample in sorted directory order, or `--task`
to select the first matching complete task key. These two selectors are mutually
exclusive. The selected sample undergoes the same validation as a direct-path
read; a damaged selected sample is not skipped in favor of another one. Hidden
transfer directories are excluded and directory symlinks are rejected. The
result adds `sample_directory` and the original `prompt` to the existing fields.

The reader preserves metadata and reports the original version, recorded commit,
sizes and measured file hashes. Copying preserves every byte and refuses a
conflicting destination. `read-sample --expected-commit <full-sha>` checks a
known revision; a well-formed recorded commit does not prove historical use.
Unknown formats are reported, never silently upgraded.

Formal logical fingerprints cover task/source/optional, plus Reference for
RV2V. They do not authenticate core video bytes. Compare measured file hashes
against a trusted release manifest separately. The validator checks canonical
field order, duplicate JSON keys, paths, full Reference inventory and media
properties. It does not silently repair older records.

For NEW formal metadata, prepare a schema-specific draft in canonical order:

```sh
python3 toolkit/run.py write-metadata work/draft.json --production-repo /path/to/your/clean/generator-repo --output work/new-metadata.json
```

The writer takes the actual clean repository HEAD and recomputes the logical
fingerprint. It does not establish historical production or source rights.
Legacy1.1 is read/copied only, never newly manufactured. Synthetic examples
continue using the explicitly separate development profile.

## Selective transfer and resume

After generating `work/demo-tv` with the quickstart:

```sh
python3 toolkit/run.py download-index work/demo-tv --output work/demo-tv/download.json
python3 toolkit/run.py fetch work/demo-tv/download.json --output work/downloaded --dry-run
python3 toolkit/run.py fetch work/demo-tv/download.json --output work/downloaded
python3 toolkit/run.py validate work/downloaded
python3 toolkit/run.py fetch work/demo-tv/download.json --output work/downloaded
```

The last command reuses verified files. The default selected-byte budget is
100MB; larger manifests require explicit `--max-bytes`. `omni-download/1`
contains `files`, each with `path`, `bytes`, `sha256`, `access`, `source`.
Source format examples (not real download links):

```json
{"kind":"relative","path":"samples/example/input_video.mp4"}
{"kind":"https","url":"https://your-data-host.example/asset.mp4"}
{"kind":"s3","bucket":"your-bucket","key":"asset.mp4","version_id":"your-version"}
```

Relative sources remain below the manifest directory. HTTPS needs no AWS
software. S3 uses an installed AWS CLI anonymously by default, or the user's own
explicit `--profile`. No credentials are distributed. `direct` is selected by
default; `official_only` and `pending` are skipped. `conditional` additionally
requires `--include-conditional` and the applicable recipient qualification;
the flag grants no rights and does not bypass the source host's access control.

Verified staging files remain under `.omni-transfer/`, outside sample layouts.
They share bytes with completed destinations. Interrupted/conflicting partials
are retained for inspection; corrupted files are never installed as complete.

## Existing outputs and Core judgments

Put existing videos under exact `<sample_id>.mp4` filenames, then:

```sh
python3 toolkit/run.py prepare-eval work/demo-tv --output work/benchmark.json
python3 toolkit/run.py import-outputs work/benchmark.json --directory work/my-outputs --model my-model --run trial-1 --output work/import.json
python3 toolkit/run.py recompute-core work/benchmark.json --judgments work/judgments.jsonl --imports work/import.json --output work/core-report.json
```

Judgment JSONL/CSV fields: `sample_id`, `task_key`, `model`, `run`, `outcome`,
`output_sha256`. Scored outcomes: `Pass`, `Fail`, `insufficient_evidence`,
`execution_failure`. Non-generated states: `missing`, `unsupported`,
`source_missing`, `generation_failure`. Optional import `--status-file` maps
sample IDs to these non-generated states. A video and a non-generated state
for the same ID are a conflict.

Identity is the pair `(task_key, sample_id)`: historical task-local IDs such as
`000001` must not be merged across tasks. When an ID occurs in several tasks,
place its video at `<task_key-with-colon-replaced-by-hyphen>/<sample_id>.mp4`
and use `<task_key>/<sample_id>` in the status mapping. Unique sample IDs keep
the flat filename form. The importer rejects collisions and ambiguous aliases.

The importer probes videos and binds hashes. The reducer rejects duplicates,
foreign identities, mixed runs, changed output hashes and unsupported samples
disguised as ordinary Fail. `--model`/`--run` select an existing run. Omitted
judgments remain unjudged; tasks stay in the original denominator. Full needs
at least 3 Pass samples per task; Mini needs 1. A custom subset needs its own
explicit manifest and cannot replace the paper's 170/141 denominators.

Without `--imports`, numeric-only aggregation clearly reports that media was
not checked. Fixture judgments in the tests are teaching examples, not model
measurements. No new generation or Judge call is implied by recomputation.
