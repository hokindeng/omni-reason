# Configure an original task

**“Supply your own input and storage locations before exporting an original task.”**

Original machine and storage locations are explicit `__OMNI_*__` placeholders.
The exporter replaces only the placeholders used by the selected task.

```bash
python3 pipelines/tasks/export.py --task tv2v:Task_10 --show-settings
```

Create a JSON file with the reported keys and your values.
[schema.json](schema.json) defines value types;
[settings.template.json](settings.template.json) lists available keys.
Unused keys are not required. Keep credentials out of this file.

```bash
python3 pipelines/tasks/export.py --task tv2v:Task_10 \
  --settings work/task-settings.json --output work/task-10
```

When `settings` is empty in the first command's output, omit `--settings`.

| Message | Action |
| --- | --- |
| Missing/unknown setting | Supply the key shown for this task using the documented type |
| Missing source resource | Restore the named [optional file](../../../docs/source-resources.md) |
| Source checksum mismatch | Use an intact checkout; do not bypass the check |
| Output must be a new directory | Choose a new destination |

The exported code is editable. Paths, source manifests and dependencies must
match your inputs. Read the [task guide](../README.md) before running it.
[New-task templates](../../templates/README.md) do not need these settings.
