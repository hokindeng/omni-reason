# Build a new Omni-Reason task

**“Build a new video task from your own material, then validate, preview and export a small dataset.”**

Define what **Input** shows, what the **instruction** asks for, and what makes
**Target** correct. Use RV2V when separate **Reference** media determines the answer.
The toolkit handles encoding, metadata, validation, preview and export;
your task supplies the transformation and semantic checks.

## Run your first task

From the repository root, use Python 3.10+ and install FFmpeg/ffprobe.
This CPU example needs no dataset, model or cloud account:

```bash
python3 toolkit/run.py doctor
python3 toolkit/run.py init-task --modality tv2v --output work/my-task
python3 toolkit/run.py plan work/my-task/config.json
python3 toolkit/run.py run work/my-task/config.json
python3 toolkit/run.py run work/my-task/config.json --validate-only
python3 toolkit/run.py preview work/my-task/data --output work/my-task/preview
```

Open `work/my-task/preview/index.html`. You should see five samples with Input
video, instruction and Target video. This scaffold highlights an object in a
procedural scene; replace its behavior with your task.

Use `--modality rv2v` and a different output directory for the reference-guided
scaffold. Its Reference specifies which object to highlight. Inspect Input,
Reference and Target together to see how the answer depends on Reference.

```text
work/my-task/
├── task.py           Definition, generation and semantic checks
├── config.json       Parameters, count and output path
├── README.md         Workspace commands
├── data/             Samples and index
└── preview/          Sample inspection page
```

## Make it your task

Edit `task.py` and `config.json`. Keep these four parts consistent:

| Part | Responsibility |
| --- | --- |
| `TASK` | ID, name, modality, meaning and RV2V reference role |
| `configure(parameters, records)` | Read parameters and resolved input records |
| `build_sample(index, seed)` | Produce frames, prompt, reference and source fields |
| `check_semantics(sample_directory, metadata)` | Check the requested relation in saved media |

Define what changes, what remains fixed, and examples that should fail.
Semantic checks inspect decoded content, not just generator-written labels.
For RV2V, test that a meaningful Reference change changes the correct answer.

Increase `count` to extend an unchanged task; completed samples are checked
and reused. Changes to code, parameters, input identity or encoder need a new
output directory. `--resume-incomplete` fills missing outputs after checking
surviving bytes.

## Use your own material or an agent

- [Own-video tutorial](own-videos.md): bind local clips, generate five examples,
  inspect, extend to twenty, recover missing files, export and read back.
- [Interface and format](format.md): precise contracts for a different task.
- [Task-building skill](skills/build-omni-reason-task/SKILL.md): give an agent
  your definition and inputs; it uses the same CLI and checks.

New datasets use `omni-reason-dev/0.1`. For existing released samples,
follow the [Data guide](../../data/README.md).
