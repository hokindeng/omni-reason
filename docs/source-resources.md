# Restore optional source resources

GitHub contains the task algorithms, templates, toolkit, model/Judge source and
small indexes. Some large input inventories and numerical observations are kept
in checksum-bound S3 archives. The [resource index](../tools/release/source-resources.json)
records each file, archive member and expected hash.

The quickstart and new-task templates need none of these extra files. Paper-result
reproduction needs the smaller results archive; some original task exports need
the complete source-resource archive.

## Inspect what is needed

From the repository root:

```bash
python3 tools/restore_source_resources.py --group tasks
python3 tools/restore_source_resources.py --group results
```

The output lists missing files, total bytes and accepted archive URIs/hashes.
After obtaining [access](access.md), download the complete source-resource
archive (about 171 MB), then restore the task resources:

```bash
mkdir -p work/downloads
aws s3 cp s3://omni-reason-1/releases/v1.0.0/code/1b2130f78b01/omni-reason-source-1b2130f78b01.tar.gz \
  work/downloads/omni-reason-source.tar.gz --profile omni-release
python3 tools/restore_source_resources.py \
  --archive work/downloads/omni-reason-source.tar.gz --group tasks
```

For numerical inputs, use the exact command in [paper reproduction](../experiments/results/README.md).
Restoration validates the whole archive and each selected member, and refuses
conflicting files. These resource archives may retain an earlier source revision:
only the listed resource files are restored, never the old README or runtime.

Only files listed in the resource index can be restored. Raw datasets, source
inventories not included there and model assets remain task-specific inputs.
