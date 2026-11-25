# Real sample examples

**“Compare real inputs, references, dataset targets and separately labeled model outputs.”**

[Media credits](../CREDITS.md) identify the selected samples and their terms.
Data strips show three chronological frames, top to bottom. Targets are dataset
supervision. CUDA videos below are actual generated answers.

| Data task | Input and supervision | Frames |
| --- | --- | --- |
| TV2V Task 264: robot highlighting | [Input](tv2v-task-264-input.png), [target](tv2v-task-264-target.png) | 0, 49, 98 |
| RV2V Task 251: robot cross-view translation | [Input](rv2v-task-251-input.png), [reference](rv2v-task-251-reference.png), [target](rv2v-task-251-target.png) | 0, 30, 59 |

The [source record](sources.json) binds each image to its exact sample, role,
original file hash and extracted frame indices. Read the task's `prompt.txt`
alongside the images. The cross-view reference is the declared target-camera
first frame; the remaining target video is supervision, not model input.

## Run the model examples

Both [model guide](../../model/README.md) examples generate 25 frames at 24 fps,
448 × 256 resolution. They use the first input window and the documented crop.

| Example | Generated video | Frame comparison |
| --- | --- | --- |
| DROID robot highlighting | [Video](tv2v-task-264-cuda.mp4) | [Input / generated / target](tv2v-task-264-cuda.jpg) |
| Custom Big Buck Bunny reference colorization | [Video](custom-colorization-cuda.mp4) | [Input / reference / generated](custom-colorization-cuda.jpg) |

[Example metadata](cuda-sources.json) records inputs, references, settings and
output hashes. The custom film example is separate from the Benchmark. Green
overlay boundaries and colorization details can differ from the source; inspect
the complete video rather than treating selected frames as a new task score.
