# Released sample format

Data and Benchmark use the same basic sample interface:

- **TV2V** (text + video → video): Input + instruction → Target.
- **RV2V** (reference + video → video): Input + instruction + Reference → Target.

The instruction is the sample's text, stored in `prompt.txt`.

The task determines what the answer video represents: an edited scene, a mask,
a trajectory, a future sequence or another visual result.

## Files and roles

| File | Meaning | Use during generation |
| --- | --- | --- |
| `input_video.mp4` | Observed video | Model input |
| `prompt.txt` | Instruction: the original sample text | Model input |
| `reference/` | Separate conditioning assets, when declared | All required assets |
| `target_video.mp4` | Expected answer | Supervision or evaluation only |
| `metadata.json` | Task, source, references and media properties | Read to interpret the sample |

Reference may contain multiple images or videos. Use the declared inventory,
rather than assuming a single file or treating Target as Reference.

## Read an actual sample

After the [Data download tutorial](README.md):

```bash
python toolkit/run.py read-sample work/selected-data --task rv2v:Task_251
```

The report supplies the actual sample directory, instruction (`prompt`), normalized metadata,
validation and file identities. `metadata.reference.assets` lists references;
resolve their paths against `sample_directory`. Use `--first` to inspect the
first sample in a directory, or pass an actual sample path directly.

The reader supports released TV2V Metadata 1.1/1.2 and RV2V Metadata 1.0. It also
reads the separate development profile used by our templates. Do not relabel
historical metadata as the development format.

## Source identities and evaluation identities

Data sample names preserve their original source identities. Benchmark indexes
add task-local evaluation slots such as `000001`. These are different names
for different purposes. The evaluation manifest's `sample_map` links each slot
to its real source directory; use that mapping when naming generated outputs.
See [evaluation](../benchmark/evaluate.md).

For new generators, use the [template format and interfaces](../pipelines/templates/format.md).
