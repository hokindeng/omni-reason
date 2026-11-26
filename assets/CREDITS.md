# Media credits

**“Identify the material behind each example and retain its source conditions when reusing it.”**

Credit belongs to the authors and contributors of the linked source projects. Our presentation and model transformations do not relicense their input media. This directory is attribution, not a blanket download or redistribution grant.

## Selected examples

| Example | Source credit | Recorded source terms |
| --- | --- | --- |
| Follow the visible robot (`robot-highlight.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |
| See the scene in depth (`depth.mp4`) | [SANPO-Synthetic](https://github.com/google-research-datasets/sanpo_dataset) | [CC-BY-4.0](../data/sources.md#s249) |
| Remove rain from a moving scene (`rain-removal.mp4`) | [Blender Foundation / Big Buck Bunny](https://peach.blender.org/about/) | [CC BY 3.0 (selected film)](../data/sources.md#s027) |
| Light the bulbs in order (`circuit-reasoning.mp4`) | Omni-Reason contributors | [Apache-2.0 for project-owned contributions; incorporated third-party material retains its own terms](../data/sources.md#s095) |
| Trace the reflected beam (`laser-reasoning.mp4`) | Omni-Reason contributors | [Apache-2.0 for project-owned contributions; incorporated third-party material retains its own terms](../data/sources.md#s095) |
| Continue the robot action (`robot-action.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |
| Highlight the visible robot (`data-robot-highlighting.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |
| Translate to the reference camera view (`data-cross-view.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |
| Try robot highlighting (`runtime-robot.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |
| Try reference-guided colorization (`runtime-colorization.mp4`) | [Blender Foundation / Big Buck Bunny](https://peach.blender.org/about/) | [CC BY 3.0 (selected film)](../data/sources.md#s027) |
| Highlight the robot in green. (`model-tour.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |
| Show the scene in depth. (`model-tour.mp4`) | [SANPO-Synthetic](https://github.com/google-research-datasets/sanpo_dataset) | [CC-BY-4.0](../data/sources.md#s249) |
| Light the connected bulbs in order. (`model-tour.mp4`) | Omni-Reason contributors | [Apache-2.0 for project-owned contributions; incorporated third-party material retains its own terms](../data/sources.md#s095) |
| Unfold the paper. Reveal the holes. (`model-tour.mp4`) | Omni-Reason contributors | [Apache-2.0 for project-owned contributions; incorporated third-party material retains its own terms](../data/sources.md#s095) |
| Move the green packet into the sink. (`model-tour.mp4`) | [DROID](https://droid-dataset.github.io/) | [CC-BY-4.0](../data/sources.md#s069) |

Rows name each clip by its MP4 file in [`showcase/`](showcase/). Pages show the same clip as `-light`/`-dark` WebP or WebM animations, with `-poster.png` stills.

## Conditions that travel with the media

- DROID: credit Alexander Khazatsky et al. and the DROID contributors. SANPO-Synthetic: credit the SANPO contributors, Google Research and Parallel Domain. Their selected dataset media use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): keep attribution, a license link and a description of changes.
- Big Buck Bunny: (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org. The selected film excerpt uses [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/); see the [film source](https://peach.blender.org/about/). Changes include simulated rain, grayscale conversion, first-frame reference extraction and model processing. This film-specific license does not cover every source in the broader Blender collection.
- Circuit, laser and paper-folding scenes are procedurally generated project material. Their sample identities are recorded below.

## Derived images, inputs and composites

- The dataset frame strips use `tv2v:Task_264` (DROID) and `rv2v:Task_251`. Their targets are supervision, not generated model answers. The cross-view reference is the task-declared first frame from the target camera.
- The robot tutorial input is `examples/robot/input.mp4`. The custom film tutorial uses `examples/colorization-bbb/input.mp4` and `reference.png`: grayscale footage and its RGB first frame. It is a separate demonstration, not an official Benchmark sample or score.
- The overview combines DROID and Big Buck Bunny frames with project-authored layout. The tour has its own selected cases in the shared manifest; tutorial inputs remain unchanged. All constituent source conditions remain.
- Logos, navigation graphics and numerical result charts are project-authored. Task 654 bundles unmodified Roboto Mono, copyright 2015 The Roboto Mono Project Authors, under its [SIL OFL 1.1](https://github.com/hokindeng/omni-reason/blob/main/pipelines/tasks/tv2v/Task_654/assets/OFL.txt).

Presentation changes include frame extraction, resizing, padding, labels and comparison layouts. Runtime examples use the documented temporal resampling and center crop; generated answers are labeled separately from dataset targets. The tour emphasizes the recorded answer while keeping its input visible. These edits do not imply source-author endorsement.

## Exact selected inputs

### tv2v:Task_264

`Task_264_robot_masked_action_visualization_000001843`

DROID 1.0.1; TRI+938130c4+2023-08-09-11h-12m-43s; 23404442.mp4

`Task_264_robot_masked_action_visualization_000003059`

DROID 1.0.1; RPL+cb4f6842+2023-05-29-18h-03m-51s

### tv2v:Task_47

`Task_47_depth_estimation_000003923`

SANPO_Synthetic; session 1f4ebaa8a3fbb660cd2d7457b80d5022ad7d3d80c424316b17f763068d0a7a4c; camera_head/left; frames 0–49

`Task_47_depth_estimation_000004677`

SANPO_Synthetic; SANPO_Synthetic:82249a829972256c41cc3489a4a4b7e13bd6e13d9a65044f7d0bc59ccc20b535:segment=0000-of-0001

### tv2v:Task_405

`Task_405_temporally_consistent_rain_restoration_000000462`

Big Buck Bunny, Blender Foundation (2008), frames 3498–3578 at 24 fps. CC BY 3.0. Simulated rain added to the input; the selected answer is the recorded Full/Transfer model output.

### tv2v:Task_407

`Task_407_circuit_connectivity_reasoning_000002528`

Original procedural circuit, candidate-000002528; generator seed 407002528. Five bulbs activate in battery-distance order after the switch closes.

### tv2v:Task_306

`Task_306_laser_reflection_path_prediction_000001033`

Procedural scene; seed 306001033

### tv2v:Task_298

`Task_298_droid_language_conditioned_robot_task_completion_000003356`

DROID 1.0.1; RPL+cb4f6842+2023-05-23-14h-47m-12s:ext1; 24013089.mp4

`Task_298_droid_language_conditioned_robot_task_completion_000014324`

DROID 1.0.1 720p subset; RPL+cb4f6842+2023-06-05-16h-05m-19s:ext1

### rv2v:Task_251

`Task_251_real_robot_cross_view_translation_000073986`

cadene/droid@c8fbc029c9786fd4377ea20d9535e86d88199c0f; episode_073986. Exterior input, wrist-camera target, and its first frame as the task-declared reference.

### custom:reference-colorization

`big-buck-bunny-3498-3578-colorization`

(c) copyright 2008, Blender Foundation / www.bigbuckbunny.org. Big Buck Bunny film excerpt, CC BY 3.0; frames 3498–3578 at 24 fps. Derived from Task 405 clean footage: grayscale input and RGB first-frame reference. This custom demonstration is not a Benchmark member.

### tv2v:Task_406

`Task_406_paper_folding_punch_unfolding_000008068`

paper_folding_punch_unfolding_procedural; candidate-000008068

File hashes and transformations are recorded in the [showcase manifest](showcase/manifest.json), [frame-strip provenance](examples/sources.json) and [CUDA example provenance](examples/cuda-sources.json).
