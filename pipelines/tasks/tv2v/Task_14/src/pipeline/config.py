from dataclasses import dataclass


TASK_ID = "Task_14"
TASK_NAME = "ball_tracking"
PIPELINE_NAME = "task-14-ball-tracking"
PIPELINE_VERSION = "1.0.2"
DATASET_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_14_ball_tracking/TrackNet/Dataset.zip"
PROMPT = (
    "Track the tennis ball through the clip. Produce the same frame-aligned video with a red "
    "circle centered at its current or temporally inferred position while it remains in frame, "
    "including frames where it is difficult to identify or occluded. Draw no circle once no ball "
    "position exists. Preserve every other visible element, frame, and timing relationship."
)


@dataclass(frozen=True)
class PipelineConfig:
    max_frames: int = 128
    minimum_remainder_frames: int = 30
    source_width: int = 1280
    source_height: int = 720
    output_width: int = 640
    output_height: int = 360
    output_fps: int = 30
    output_gop_size: int = 1
    output_b_frames: int = 0
    circle_radius: int = 14
    circle_stroke: int = 3
    circle_rgb: tuple[int, int, int] = (237, 28, 36)
    expected_pre_exclusion_windows: int = 186
    expected_eligible_windows: int = 185
