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

Create a free account on [Platform](https://platform.omni-reason.com/register),
then sign in and generate:

```bash
omni-reason login
omni-reason tv2v "Highlight the visible robot in green." --input input.mp4 --output answer.mp4
```

Use `omni-reason tv2v` for your own video and instruction, and `omni-reason rv2v`
when you also supply a reference. See the [API and CLI guide](https://platform.omni-reason.com/docs).

## Work from this source

A checkout runs its own scripts: `python model/run.py`, `python benchmark/evaluate.py`,
`python training/run.py` and `python toolkit/run.py`. To import the modules, run
`python -m pip install -e .` (installed as `omni-reason-source`, without the
`omni-reason` command).
