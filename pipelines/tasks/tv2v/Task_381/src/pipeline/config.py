from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_381"
TASK_NAME = "subject_aware_background_bokeh_editing"
PIPELINE_VERSION = "0.1.0"
DATASET = "J-HMDB Sentences"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_381_subject_aware_background_bokeh_editing_data-pipeline"
)

EXPECTED_CANDIDATES = 928
EXPECTED_ACTIONS = 21
EXPECTED_FRAMES = 31_838
WIDTH = 320
HEIGHT = 240
FPS = 25

BLUR_RADIUS = 8.0
MASK_DILATION_KERNEL = 7
MASK_FEATHER_RADIUS = 1.5
ENCODE_CRF = 18
ENCODE_KEYINT = 25
ENCODE_PIXEL_FORMAT = "yuv420p"

# The official 30-FPS AVI release is a temporal re-encode of the 25-FPS
# annotation frames. Default FFmpeg nearest rounding recovers every annotated
# frame except these six 19-frame clips, which require upper-bound rounding.
ROUND_UP_VIDEO_IDS = frozenset(
    {
        "Faith_Rewarded_throw_f_nm_np1_ri_bad_9",
        "Goal_1_@_2_kick_ball_f_cm_np1_fr_goo_2",
        "IamLegend_sit_f_cm_np1_fr_med_24",
        "RATRACE_stand_f_cm_np1_le_med_35",
        "Torwarttraining_catch_u_cm_np1_fr_bad_4",
        "Veoh_Alpha_Dog_1_throw_u_nm_np1_ri_med_25",
    }
)

PROMPT_TEMPLATE = (
    'Keep the subject described as "{description}" sharp throughout the video and '
    "apply a stable shallow-depth-of-field blur to the background only."
)


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    output_root: Path
    repository_root: Path
    formal: bool = False
    allow_partial_source: bool = False

    def validate(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"raw_root does not exist: {self.raw_root}")
        if self.formal and self.allow_partial_source:
            raise ValueError("formal generation forbids a partial source")
