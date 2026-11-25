# Task interface and dataset format

[First task](README.md) · [Own-video tutorial](own-videos.md)

## Task module

| Interface | Contract |
| --- | --- |
| `TASK` | `id`, `name`, `modality`, `description`; RV2V adds `reference_role` |
| `configure(parameters, records)` | Receive explicit parameters and validated input records |
| `build_sample(index, seed)` | Return one sample; one-based `index` selects `records[index - 1]` |
| `check_semantics(sample_directory, metadata)` | Inspect saved media; return a list of failures |

`build_sample` returns `width`, `height`, `fps`, `input` and `target` (lists of
RGB24 frame bytes), `prompt`, optional `facts` and `reference`. Reference keys
are paths below `reference/`; values hold `bytes`, `mime_type` and media `properties`.

For declared inputs, preserve `source_dataset`, `source_sample_id`, `source_uri`
and `asset_origin` from the selected record. The writer supplies filenames,
encoding, metadata and fingerprints. Keep output IDs separate from upstream IDs.

`media.probe(path)` reads geometry, frame rate and count.
`media.decode(path, width, height)` returns native RGB frames without resizing.
Any preprocessing belongs in the task definition.

## Configuration and inputs

`config.json` uses `schema: omni-task-config/1`, `task_file`, `output`, `count`,
`seed`, `parameters` and optional `input_manifest`. Paths resolve relative to
the config. Environment variables do not silently replace task settings.

An input manifest uses paths relative to its own directory:

```json
{
  "schema": "omni-user-inputs/1",
  "records": [
    {
      "id": "clip-001",
      "input": "clips/clip-001.mp4",
      "reference": "references/clip-001.png",
      "source": {
        "dataset": "my-recorded-clips",
        "uri": "local://clip-001",
        "asset_origin": "Clips recorded by me."
      }
    }
  ]
}
```

TV2V omits `reference`. IDs must be unique. Local files are checked and
fingerprinted; descriptive remote URIs are not downloaded. `configure` receives
resolved `Path` objects, preserving `id`, `source` and optional `facts`.
Declare the full intended list before the first run.

## Output and repeat runs

```text
data/
├── dataset.json
├── index.jsonl
└── samples/<sample_id>/
    ├── input_video.mp4
    ├── prompt.txt
    ├── target_video.mp4
    ├── metadata.json
    └── reference/              RV2V assets
```

The profile `omni-reason-dev/0.1` records actual task/source identity. New samples
are not historical Final or frozen Benchmark data.

Generation creates missing samples and validates completed ones. Increasing
`count` preserves earlier samples; shrinking below the existing count is rejected.
`--resume-incomplete` regenerates the expected sample, compares surviving bytes,
then fills missing files. Differences stop the operation. Changes to code,
parameters, inputs or encoder need a new output directory. The derived index
may be refreshed after generation.

## Validation and export

Structural checks cover layout, identities, reference inventory, hashes and
decoded media. Semantic checks run the selected task module. The procedural
scaffold checks object selection; the own-video example checks frame order and
reference-conditioned direction. These checks do not certify arbitrary new tasks.

Preview Input, instruction, Reference and Target together. A generated preview
does not mean anyone watched it.

JSONL export is an index with paths relative to the dataset root.
TAR includes media and a refreshed index. Export validates structure.
For semantic readback, extract TAR and use `--validate-only` with the same
configuration, changing only the output directory.

Encoded-byte equality is tested within a pinned environment; cross-platform
identity is not assumed. Generation has no default cloud or publication step.
