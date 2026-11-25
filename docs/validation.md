# Validate data and check the toolkit

Structural validation checks required files, schema, media properties, identities
and the complete Reference inventory. Semantic validation executes the selected
task's checks against decoded media. Inspect the actual clips as well: a valid
file structure does not establish that the requested task was solved.

First create a small task using the [template tutorial](../pipelines/templates/README.md).
Use Python 3.10+ and FFmpeg/ffprobe. From the repository root:

```bash
python3 toolkit/run.py init-task --modality tv2v --output work/my-task
python3 toolkit/run.py run work/my-task/config.json
python3 toolkit/run.py run work/my-task/config.json --validate-only
python3 toolkit/run.py preview work/my-task/data --output work/my-task/preview
```

If you already created that task, start with `--validate-only`; do not initialize
over an existing workspace. Open `work/my-task/preview/index.html` to compare
Input, instruction and Target. For RV2V, use a separate task directory and
`--modality rv2v`, then inspect Reference as well.

## Run behavioral checks

Tests live beside the module whose behavior they protect. They are for
contributors; using the model or downloading data does not require running
the test suite. Fixtures and generated reports stay out of the runtime package.

Model input, download and output-preservation checks run without weights or CUDA:

```bash
PYTHONPATH=model python3 -B -m unittest discover -s model/tests -p test_cli.py -v
```

Serialization checks use the installed model environment:

```bash
work/model-env/bin/python -m unittest discover -s model/tests -v
```

For training, use the prepared model environment and run:

```bash
PYTHONPATH=training work/model-env/bin/python -m unittest discover -s training/tests -v
```

These CPU tests compare complete states across a process restart and verify
sharded initialization. Device execution and full-size export/inference use the
[Trainium walkthrough](../training/README.md); CPU checks do not replace that run.

CI also runs these component and training tests on CPU, using Python 3.12 and
the installed source package and training source. This needs no weights, cloud
credentials or Judge API. The separate toolkit jobs cover Python 3.11 and 3.12.

For data and toolkit workflows:

```bash
PYTHONPATH=toolkit python3 -B -m unittest discover -s toolkit/tests -v
python3 -B -m unittest discover -s data/tests -v
python3 -B -m unittest discover -s benchmark/tests -v
python3 tools/test_selective_download.py -v
python3 tools/test_fetch_final.py -v
python3 data/catalog.py --output data/tasks.md --check
```

Use the [data environment](access.md#prepare-the-environment), including boto3,
for storage tests. The task-catalog check detects drift in the readable catalog.

The toolkit checks generation, user inputs, semantic mismatches, stable first-N
extension, missing-file recovery, schema compatibility, transfer integrity,
output imports and Core aggregation. The private historical-validator oracle
is optional and explicitly skipped outside its original environment; it is not
a dependency of the public workflow.

Fixtures are retained below `acceptance/` for inspection. These generated files
are development artifacts, not benchmark observations. See
[tested scope](acceptance.md) for the independent task/skill, model, Judge,
data-index and recorded-output evidence.
