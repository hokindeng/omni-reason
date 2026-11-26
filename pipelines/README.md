# Data pipelines

**“Study the 340 original task pipelines, or use the templates and skill to
build a new task from your own material.”**

Both routes use Input + instruction + optional Reference → Target.

| Goal | Start here | What you get |
| --- | --- | --- |
| Understand or adapt a paper task | [Original tasks](tasks/README.md) | Method, required inputs, runnable entry and checks |
| Build your own task | [Templates](templates/README.md) | A working small dataset, preview, validation and export |

```text
pipelines/
├── tasks/
│   ├── README.md               Find, configure and export a task
│   ├── registry.json           One implementation per task; upstream identities
│   ├── export.py               Create an independent task checkout
│   ├── configuration/          Explicit task location settings
│   ├── tests/                  Export regression tests
│   ├── tv2v/Task_*/             282 video + instruction tasks (281 Task_* plus S-269)
│   └── rv2v/Task_*/             58 tasks with reference media
└── templates/
    ├── README.md               First runnable task
    ├── own-videos.md            Complete tutorial with your clips
    ├── format.md               Task interface and output format
    ├── tv2v/ and rv2v/          Editable task scaffolds
    ├── prepare-own-videos.py    Bind local clips and source descriptions
    ├── own-video-task.py        Temporal-order example and semantic checker
    ├── skills/                 Agent workflow using these same tools
    └── tests/                  Generation, recovery and export checks
```

Original tasks have task-specific source and dependency requirements.
Their methods can be read without acquiring the inputs; running one requires
the inputs described in its guide. Templates provide a common CPU workflow
for new tasks, without our production infrastructure.

To use released samples or evaluate a model, go directly to
[Data](../data/README.md) or [Benchmark](../benchmark/README.md).
