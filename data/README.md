# Omni-Reason-Data

**“Download selected visual tasks and use their input–instruction–target pairs
for training, data analysis or task development.”**

Samples are downloaded with the [`omni-reason` command](../docs/cli.md) and read with the
source toolkit. Neither needs model weights or a GPU.

Omni-Reason-Data contains 30,655,520 sample pairs across 340 tasks, organized into
9 capability families and 34 sub-capabilities. Start with a task, download a few
samples, and inspect their input–instruction–target relationship.

For model comparison, use the separately prepared fixed samples in
[Omni-Reason-Bench](../benchmark/README.md).

## Understand a sample

### Highlight the visible robot (TV2V)

The instruction asks for a green overlay
on the robot. The target preserves the scene and marks the visible robot as it moves.

<!-- media:data-robot-highlighting:start -->
<a href="https://platform.omni-reason.com/brand/data-robot-highlighting.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/data-robot-highlighting-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/data-robot-highlighting-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/data-robot-highlighting-dark.webp"><img src="../assets/showcase/data-robot-highlighting-light.webp" alt="Highlight the visible robot" width="100%"></picture></a>

[Media credits](../assets/CREDITS.md)

<!-- media:data-robot-highlighting:end -->

### Change the camera view (RV2V)

An external-camera video is paired with
a first-frame image from the wrist camera. The target shows the same action
from that reference view.

<!-- media:data-cross-view:start -->
<a href="https://platform.omni-reason.com/brand/data-cross-view.mp4"><picture><source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="../assets/showcase/data-cross-view-dark-poster.png"><source media="(prefers-reduced-motion: reduce)" srcset="../assets/showcase/data-cross-view-light-poster.png"><source media="(prefers-color-scheme: dark)" srcset="../assets/showcase/data-cross-view-dark.webp"><img src="../assets/showcase/data-cross-view-light.webp" alt="Translate to the reference camera view" width="100%"></picture></a>

[Media credits](../assets/CREDITS.md)

<!-- media:data-cross-view:end -->

### From an example to its files

Each sample contains the inputs given to a model—video, instruction and any
required references—and a target video used to train it or evaluate its answer.
The examples above show these dataset targets. Downloaded samples use this structure:

```text
<sample_id>/
├── input_video.mp4       Input
├── prompt.txt            Instruction
├── target_video.mp4      Target for supervision or evaluation
├── metadata.json        Task, source and media information
└── reference/           Reference assets, when required
```

The [format reference](format.md) explains each file, optional reference assets
and how to read the metadata.

## Find a task

Check [sources and licenses](sources.md) for the task's upstream material before
applying. The source directory is a terms reference, not an access grant.

The [340-task catalog](tasks.md) lists task names, capability, sample counts,
Main/Transfer membership and production implementations. Each task guide shows
its sub-capability, observed scene domains and Task Core for GPT-as-Judge.
There are 282 TV2V and
58 RV2V tasks. Use the full task key, such as `tv2v:Task_264`.

## Download and read your first samples

Apply on [Platform](https://platform.omni-reason.com/data) and follow
[access and environment setup](../docs/access.md). Data applications
ask for your name, email, affiliation, intended use and task selection. Approval
is personal and limited to the approved sources and sample scope.

Run these commands from the repository root, with that environment activated.

Install the command and sign in with the account that was approved:

```bash
python -m pip install "omni-reason>=1.1.0"
omni-reason login
```

Select only approved tasks and sample counts. Benchmark has its own application on
[Platform](https://platform.omni-reason.com/bench); recorded inference uses separate access.

Browse without downloading media, then check both tasks' access:

```bash
omni-reason data tasks --search robot
omni-reason data check-access --task tv2v:Task_264 --task rv2v:Task_251
```

Preview five samples from each task:

```bash
omni-reason data download \
  --task tv2v:Task_264 --task rv2v:Task_251 --limit-per-task 5 \
  --output work/selected-data --max-bytes 1000000000
```

The preview reports 10 samples and their media size. It may cache small sample
indexes, but does not transfer sample media. Download the same selection, then
read it with the source toolkit, which needs FFmpeg:

```bash
omni-reason data download \
  --task tv2v:Task_264 --task rv2v:Task_251 --limit-per-task 5 \
  --output work/selected-data --max-bytes 1000000000 --execute
python toolkit/run.py read-sample work/selected-data --task tv2v:Task_264
python toolkit/run.py read-sample work/selected-data --task rv2v:Task_251
```

Download returns `status: PASS`. Each reader report includes the actual
`sample_directory`, instruction, normalized metadata, media validation and
file hashes. Open the reported sample and compare Input, instruction, Reference
and Target. Reading checks structure and media properties, not task correctness.

## Expand your selection

Repeat `--task` to add tasks. Increase `--limit-per-task` to get more samples,
or use `--all-samples` for the selected tasks. `--all-tasks` is a separate,
explicit choice. Preview the selected size and increase `--max-bytes` when
needed; the collection is about 81.11 TB, so start small.

Repeat the same download command to continue an interruption or reuse verified
files. Keep its output directory and hidden transfer/index state together.
Conflicting files are preserved and reported; do not overwrite them to force a
successful download. See [access troubleshooting](../docs/access.md#troubleshooting).

## Resource organization and next steps

S3 `releases/v1.0.0/data/` supplies task catalogs and version-bound indexes.
Actual sample bytes remain in `tv2v-data` and `rv2v-data`. The downloader
resolves these locations and retrieves the selected versions.
[Platform](https://platform.omni-reason.com/data) provides the Data description and access entry.

The collection does not include historical LTX-preencoded training artifacts
or the exact sampled-training list. To fine-tune Omni-Reason, turn selected
input/target pairs into the small manifest in the [training guide](../training/README.md#encode-a-small-dataset).
Use the
[fixed benchmark](../benchmark/README.md) for model comparison, or
[templates](../pipelines/templates/README.md) to build new data.

For programmatic task discovery, `task-catalog.json` contains names, counts and
implementation paths; `tasks.jsonl` describes task semantics and input conditions.
The storage manifest is maintained on S3, not as a second editable copy here.

Maintainers can regenerate the readable catalog with
`python data/catalog.py --output data/tasks.md`; `--check` checks for drift.

## Files in this module

```text
data/
├── README.md           First-use guide
├── format.md           Released sample format
├── tasks.md            Readable task catalog
├── task-catalog.json   Task names, counts and pipeline locations
├── tasks.jsonl         Task semantics and input conditions
├── sources.json        Source identities, recorded terms and task attribution
├── sources.md          Generated source/terms directory
├── sources.py          Render the directory or query one task offline
├── catalog.py          Render and check the readable catalog
├── requirements.txt    CPU download dependency
└── tests/              Access and catalog contract checks
```

Samples are downloaded with the `omni-reason` command, which is maintained in its own
repository. `toolkit/omni_data/` reads and checks them.

The tests check access failures and the toolkit entry points. Run `python -m unittest discover -s data/tests -v` in the data
environment; no credentials or sample downloads are needed for these tests.
For real samples, use the access/download/read sequence above.
