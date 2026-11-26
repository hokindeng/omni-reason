# Shared utilities

**“Transfer selected resources, restore optional files and prepare source packages with shared utilities.”**

Run these tools from the repository root. Each accepts `--help`.
User workflows have their own module entry points. These utilities supply
shared transfer, archive restoration and packaging operations.

| Tool | Purpose | Requirements |
| --- | --- | --- |
| `fetch_final.py` | Preview sample count, bytes and first sample path; download by exact S3 version | Python + boto3 + granted access |
| `extract_release.py` | Extract verified TAR shards into a new directory | Python standard library |
| `restore_source_resources.py` | Restore large input inventories or scalar data from a verified archive | Python standard library |
| `build_data_shards.py` | Build deterministic shards from a declared asset manifest | Python standard library; use the source contract |

For the supported user workflows, start with [data](../data/README.md),
[benchmark](../benchmark/README.md), [source resources](../docs/source-resources.md)
or [task export](../pipelines/tasks/configuration/README.md). `python toolkit/run.py` provides
the general toolkit commands; the PyPI `omni-reason` command downloads Data and
Benchmark samples. Validation/build helpers
preserve their source contracts; they are not required to browse the release.

Task exports preserve links within the selected task. Markdown links to other
files in the release package open the public GitHub repository; images use raw
file URLs. Links escaping the package are rejected before an export is written.
The exported root README is the actual task guide;
exporting does not acquire inputs or execute the pipeline. Run the offline
regression checks with `python3 pipelines/tasks/tests/test_export.py -v`.

The [evaluation tutorial](../benchmark/evaluate.md) connects output import, actual
Judge runs, hash-checked conversion and report generation. Adapter regression
checks run with `python3 -m unittest discover -s benchmark/tests -v`; their decisions are
explicit offline fixtures, not model measurements.
