# Use Omni-Reason from your terminal

**“Generate a video online and download approved research data through one command.”**

The `omni-reason` package and its full guide are maintained separately from this
repository. Install it from PyPI in a dedicated Python 3.11+ environment:

```bash
python -m pip install omni-reason
omni-reason --help
```

The [package page](https://pypi.org/project/omni-reason/) has the complete guide:
hosted generation, Data and Benchmark downloads.

## Generate a video on Platform

Create a free account on [Platform](https://platform.omni-reason.com/register).
Run these commands from the repository root; the example clip ships in
`assets/examples/`. First check the input without signing in or uploading:

```bash
omni-reason tv2v "Create a frame-aligned depth visualization. Show the nearest surfaces in dark purple or blue and the farthest in dark red." \
  --input assets/examples/custom-colorization-cuda.mp4 --output answer.mp4 --dry-run
```

`--dry-run` checks the files and options locally and submits nothing. Then sign
in and run the same command without `--dry-run`:

```bash
omni-reason login
omni-reason tv2v "Create a frame-aligned depth visualization. Show the nearest surfaces in dark purple or blue and the farthest in dark red." \
  --input assets/examples/custom-colorization-cuda.mp4 --output answer.mp4
```

Use `omni-reason tv2v` for your own video and instruction, and `omni-reason rv2v`
when you also supply a reference with `--reference`. See the
[API and CLI guide](https://platform.omni-reason.com/docs).

### Resume a request

When Platform accepts a request, the command prints its task ID and waits for the
answer (up to 30 minutes; change this with `--timeout`). It saves the request
next to the output as `answer.mp4.omni.json`. If the command stops, run the same
command with the same `--output` again: it reattaches to the same task instead of
submitting a new one. A different request needs a different output path.

To submit without waiting, add `--no-wait`. Then use the task ID:

```bash
omni-reason jobs get TASK_ID                          # show the current state
omni-reason jobs watch TASK_ID                        # wait until it finishes
omni-reason jobs download TASK_ID --output answer.mp4 # save the answer
omni-reason jobs cancel TASK_ID                       # stop the task
```

An interrupted `jobs download` keeps a `.part` file; run it again to continue.

## Work from this source

A checkout runs its own scripts: `python model/run.py`, `python benchmark/evaluate.py`,
`python training/run.py` and `python toolkit/run.py`. To import the modules, run
`python -m pip install -e .`. This installs the source package
(`omni-reason-source`) and, as a dependency, the `omni-reason` command.
