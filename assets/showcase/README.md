# Video examples

**“Watch synchronized inputs and answers to understand a task before running or evaluating it.”**

Real clips make the input, instruction and answer visible. Full source media remain in the versioned S3 release.

[Watch the model tour](model-tour.mp4) for 5 selected tasks, then explore the individual examples. The tour selects for clear task effects and visual variety; the tutorial cases retain their fixed downloadable inputs. [Media credits](../CREDITS.md) identify selected sources and their conditions.

## Recorded model answers

| Example | Task | Video |
| --- | --- | --- |
| Follow the visible robot | `tv2v:Task_264` | [Play](robot-highlight.mp4) |
| See the scene in depth | `tv2v:Task_47` | [Play](depth.mp4) |
| Remove rain from a moving scene | `tv2v:Task_405` | [Play](rain-removal.mp4) |
| Light the bulbs in order | `tv2v:Task_407` | [Play](circuit-reasoning.mp4) |
| Trace the reflected beam | `tv2v:Task_306` | [Play](laser-reasoning.mp4) |
| Continue the robot action | `tv2v:Task_298` | [Play](robot-action.mp4) |

## Run the published examples

| Example | Task | Video |
| --- | --- | --- |
| Try robot highlighting | `tv2v:Task_264` | [Play](runtime-robot.mp4) |
| Try reference-guided colorization | `custom:reference-colorization` | [Play](runtime-colorization.mp4) |

## Understand data targets

| Example | Task | Video |
| --- | --- | --- |
| Highlight the visible robot | `tv2v:Task_264` | [Play](data-robot-highlighting.mp4) |
| Translate to the reference camera view | `rv2v:Task_251` | [Play](data-cross-view.mp4) |

## Read the evidence

The [shared manifest](manifest.json) records full original instructions, sample identities, source hashes, roles and presentation transforms. Recorded paper clips are selected examples, not a new quality measurement. Current-runtime clips are separate from paper results; data targets are supervision, not generated answers.

Input appears first, the instruction types quickly, then the complete recorded answer plays at its original speed. The homepage tour gives the answer more space. These short editorial introductions do not represent inference latency. Full instructions and technical settings remain in the manifest; reference images stay static.

Transparent images and animations follow the page theme. The homepage tour and module examples loop. GitHub reduced-motion preferences receive a still image; select an animation to open its video. HF embeds muted looping videos with playback controls and an MP4 source fallback. MP4 downloads have a fixed canvas.

Paper and data comparisons preserve aspect ratio. The short runtime examples match the documented first-window resampling and crop. Action prediction and paper unfolding play the complete observed input first, then reveal the continuation while holding the input end frame. No model content is repaired.

See the [complete results](../../experiments/results/tables.md) and [recorded-output guide](../../experiments/inference/README.md) for coverage and original downloads.
