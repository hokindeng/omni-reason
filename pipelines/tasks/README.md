# The 340 paper-task implementations

**“Find an original task, understand its construction and export its code for your own environment.”**

Start with the [task catalog](../../data/tasks.md): search by capability, task
name, modality or benchmark split. Each task has one final directory and one
README, followed by its source and task-specific checks.

A task guide identifies its **capability, sub-capability and observed scene domains**,
explains inputs and targets, shows an example and states the **Task Core** used by
GPT-as-Judge. It then follows the processing steps and explains how to run the code.
Scene domains describe annotated examples and may overlap; they do not limit
where a model can be used. The [judging standard](../../benchmark/judge/README.md#judging-standard)
distinguishes task success from dataset-production checks.
Input datasets, annotations and model assets are separate from the code.

## Export a task

Run from the repository root with Python 3.10+ and Git.
First inspect only the settings required by your selected task:

```bash
python3 pipelines/tasks/export.py --task tv2v:Task_119 --show-settings
```

For this task, create `work/task-settings.json` with your own input bucket:

```json
{"__OMNI_TV2V_BUCKET__": "your-input-bucket"}
```

The bucket value describes source provenance; generation reads local files
and does not upload outputs. Export a new checkout:

```bash
python3 pipelines/tasks/export.py --task tv2v:Task_119 \
  --settings work/task-settings.json --output work/task-119
```

The task's **README, source, dependencies and checks** are in
`work/task-119/pipelines/tv2v/Task_119/`; run its commands from that folder.
The checkout root `work/task-119/` holds `SOURCE.json` and, where task code
expects them, shared `reference/` or `audit/` contracts. Follow the task README
to install dependencies and provide inputs. Export verifies hashes and applies
explicit settings; it does not acquire data, install dependencies or execute
generation. For tasks reporting no settings, omit `--settings`.

The exported `SOURCE.json` records upstream identity and delivered/configured
file hashes. Its new Git commit identifies the exported code. The shared
contracts let original checks run without the original monorepo.

## Inputs and environments

Use each task's dependency file in an isolated environment, plus the media and
system tools named in its guide. There is no single environment for all 340
implementations. Individual tasks may need a newer Python or specialized software.

If export reports a missing file, restore the
[optional source resources](../../docs/source-resources.md).
The [configuration reference](configuration/README.md) covers settings and errors.

Source tests do not establish full-corpus regeneration. Data catalog counts
describe the released collection, whose samples may span multiple processing
modes. Task 119 exposes whole-scene and Carla-window generation in one implementation.

For new tasks without the original input requirements, use the
[templates](../templates/README.md). Source and component terms remain in
[component licenses](../../docs/licenses.md).
