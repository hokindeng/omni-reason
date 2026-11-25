from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


TASK_ID = "Task_195"
TASK_NAME = "subject_auto_reframe"
TASK_MODALITY = "v2v"
DATASET_NAME = "GOT-10k"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

PROMPT = (
    "The cyan square in the input video marks the exact region to use for the target. "
    "Output the visual content inside that moving square as a 512-by-512 video, without "
    "the guide itself. Preserve the timing and scene content, follow the guide smoothly, "
    "hold the framing steady if the main subject briefly disappears, and do not alter "
    "anything except cropping and resizing."
)
PROMPT_BYTES = PROMPT.encode("utf-8")

SOURCE_FPS = 10.0
WINDOW_FRAMES = 100
WINDOW_STRIDE_FRAMES = 100
MIN_WINDOW_FRAMES = 40
MAX_ABSENCE_RATIO = 0.20
OVERSIZED_BBOX_LONG_SIDE_FRACTION = 0.80
MAX_OVERSIZED_FRAME_RATIO = 0.50

CROP_STYLE_VERSION = "subject-auto-reframe-v3-guided-loose"
BBOX_TO_CROP_SIDE_MULTIPLIER = 3.0
SMOOTH_SIGMA_FRAMES = 9.0
GAUSSIAN_TRUNCATE_SIGMA = 4.0
GAUSSIAN_BOUNDARY_MODE = "nearest"
ABSENCE_PRE_SMOOTH_FILL_MODE = "previous-valid; leading-first-following-valid"
ABSENCE_FINAL_HOLD_MODE = "previous-valid-final-window; leading-first-valid-window"
MIN_CROP_SIDE_FRACTION = 0.35
MAX_CROP_SIDE_FRACTION = 1.00
MAX_TARGET_UPSCALE_FACTOR = 1.50
SUBJECT_CENTER_TOLERANCE_SIDE_FRACTION = 0.20
MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION = 0.075
MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION = 0.25
MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION = 0.25
CLAMP_RULE = (
    "side=[max(0.35*min(H,W),min(min(H,W),512/1.5)),min(H,W)] "
    "and >=3*visible-bbox-long-side; "
    "project-center-to-contain-visible-bbox-with-preferred-0.2-side-offset; "
    "translate-square-fully-in-bounds"
)
TARGET_WIDTH = 512
TARGET_HEIGHT = 512
RESIZE_FILTER = "bicubic"
TRAJECTORY_DIGEST_ROUND_DECIMALS = 6

CROP_GUIDE_COLOR_NAME = "cyan"
CROP_GUIDE_RGB = (0, 255, 255)
CROP_GUIDE_SHADOW_RGB = (0, 0, 0)
CROP_GUIDE_STROKE_SHORT_SIDE_FRACTION = 0.006
CROP_GUIDE_MIN_STROKE_PIXELS = 2
CROP_GUIDE_SHADOW_EXTRA_PIXELS = 2
CROP_GUIDE_RASTERIZATION = (
    "floor-left-top;ceil-right-bottom-minus-one;clip-to-source-raster"
)

INPUT_FILENAME = "input_video.mp4"
TARGET_FILENAME = "target_video.mp4"
PROMPT_FILENAME = "prompt.txt"
METADATA_FILENAME = "metadata.json"
EXPECTED_SAMPLE_FILES = {
    INPUT_FILENAME,
    TARGET_FILENAME,
    PROMPT_FILENAME,
    METADATA_FILENAME,
}
MAX_ROUNDTRIP_RGB_ERROR = 2

ENCODING_CODEC = "libx264"
ENCODING_PRESET = "medium"
ENCODING_CRF = 0
ENCODING_PIXEL_FORMAT = "yuv444p"
ENCODING_THREADS = 1
ENCODING_X264_PARAMS = (
    "threads=1:lookahead_threads=1:sync-lookahead=0:"
    "colorprim=bt709:transfer=bt709:colormatrix=bt709"
)
ENCODING_COLOR = "bt709"
ENCODING_MOVFLAGS = "+faststart"
ENCODING_CREATION_TIME = "1970-01-01T00:00:00Z"

EXPECTED_TRAIN_SEQUENCES = 9_335
EXPECTED_VAL_SEQUENCES = 180
KNOWN_SOURCE_EXCLUSIONS = {
    "GOT-10k_Train_004419": (
        "present frame 0 has non-positive bbox in GOT-10k_Train_004419"
    ),
    "GOT-10k_Train_005912": (
        "present frame 144 has non-positive bbox in GOT-10k_Train_005912"
    ),
    "GOT-10k_Train_007788": (
        "present frame 211 has non-positive bbox in GOT-10k_Train_007788"
    ),
    "GOT-10k_Train_007947": (
        "frame geometry drift in GOT-10k_Train_007947: "
        "00000192.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_007948": (
        "frame geometry drift in GOT-10k_Train_007948: "
        "00000172.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008004": (
        "frame geometry drift in GOT-10k_Train_008004: "
        "00000141.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008005": (
        "frame geometry drift in GOT-10k_Train_008005: "
        "00000101.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008006": (
        "frame geometry drift in GOT-10k_Train_008006: "
        "00000102.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008007": (
        "frame geometry drift in GOT-10k_Train_008007: "
        "00000132.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008008": (
        "frame geometry drift in GOT-10k_Train_008008: "
        "00000131.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008009": (
        "frame geometry drift in GOT-10k_Train_008009: "
        "00000082.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008010": (
        "frame geometry drift in GOT-10k_Train_008010: "
        "00000081.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008011": (
        "frame geometry drift in GOT-10k_Train_008011: "
        "00000112.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008012": (
        "frame geometry drift in GOT-10k_Train_008012: "
        "00000131.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008025": (
        "frame geometry drift in GOT-10k_Train_008025: "
        "00000352.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Train_008628": (
        "present frame 13 bbox does not intersect source frame in GOT-10k_Train_008628"
    ),
    "GOT-10k_Train_008630": (
        "present frame 0 bbox does not intersect source frame in GOT-10k_Train_008630"
    ),
    "GOT-10k_Train_009058": (
        "present frame 17 bbox does not intersect source frame in GOT-10k_Train_009058"
    ),
    "GOT-10k_Train_009059": (
        "present frame 168 bbox does not intersect source frame in GOT-10k_Train_009059"
    ),
    "GOT-10k_Val_000136": (
        "frame geometry drift in GOT-10k_Val_000136: "
        "00000112.jpg is (1280, 720), expected (1920, 1080)"
    ),
    "GOT-10k_Val_000137": (
        "frame geometry drift in GOT-10k_Val_000137: "
        "00000252.jpg is (480, 360), expected (640, 480)"
    ),
}
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_195_subject_auto_reframe_data-pipeline"
)


def canonical_generation_config() -> dict[str, Any]:
    return {
        "source_fps": SOURCE_FPS,
        "window_frames": WINDOW_FRAMES,
        "window_stride_frames": WINDOW_STRIDE_FRAMES,
        "min_window_frames": MIN_WINDOW_FRAMES,
        "max_absence_ratio": MAX_ABSENCE_RATIO,
        "oversized_bbox_long_side_fraction": (OVERSIZED_BBOX_LONG_SIDE_FRACTION),
        "max_oversized_frame_ratio": MAX_OVERSIZED_FRAME_RATIO,
        "crop_style_version": CROP_STYLE_VERSION,
        "bbox_to_crop_side_multiplier": BBOX_TO_CROP_SIDE_MULTIPLIER,
        "smooth_sigma_frames": SMOOTH_SIGMA_FRAMES,
        "gaussian_truncate_sigma": GAUSSIAN_TRUNCATE_SIGMA,
        "gaussian_boundary_mode": GAUSSIAN_BOUNDARY_MODE,
        "absence_pre_smooth_fill_mode": ABSENCE_PRE_SMOOTH_FILL_MODE,
        "absence_final_hold_mode": ABSENCE_FINAL_HOLD_MODE,
        "min_crop_side_fraction": MIN_CROP_SIDE_FRACTION,
        "max_crop_side_fraction": MAX_CROP_SIDE_FRACTION,
        "max_target_upscale_factor": MAX_TARGET_UPSCALE_FACTOR,
        "subject_center_tolerance_side_fraction": (
            SUBJECT_CENTER_TOLERANCE_SIDE_FRACTION
        ),
        "max_crop_center_step_short_side_fraction": (
            MAX_CROP_CENTER_STEP_SHORT_SIDE_FRACTION
        ),
        "max_crop_center_step_crop_side_fraction": (
            MAX_CROP_CENTER_STEP_CROP_SIDE_FRACTION
        ),
        "max_crop_side_step_crop_side_fraction": (
            MAX_CROP_SIDE_STEP_CROP_SIDE_FRACTION
        ),
        "clamp_rule": CLAMP_RULE,
        "target_width": TARGET_WIDTH,
        "target_height": TARGET_HEIGHT,
        "resize_filter": RESIZE_FILTER,
        "input_crop_guide": {
            "color_name": CROP_GUIDE_COLOR_NAME,
            "rgb": CROP_GUIDE_RGB,
            "shadow_rgb": CROP_GUIDE_SHADOW_RGB,
            "stroke_short_side_fraction": CROP_GUIDE_STROKE_SHORT_SIDE_FRACTION,
            "minimum_stroke_pixels": CROP_GUIDE_MIN_STROKE_PIXELS,
            "shadow_extra_pixels": CROP_GUIDE_SHADOW_EXTRA_PIXELS,
            "rasterization": CROP_GUIDE_RASTERIZATION,
            "target_contains_guide": False,
        },
        "trajectory_digest_round_decimals": TRAJECTORY_DIGEST_ROUND_DECIMALS,
        "max_roundtrip_rgb_error": MAX_ROUNDTRIP_RGB_ERROR,
        "known_source_exclusions": dict(sorted(KNOWN_SOURCE_EXCLUSIONS.items())),
        "prompt_utf8_hex": PROMPT_BYTES.hex(),
        "encoding": {
            "codec": ENCODING_CODEC,
            "preset": ENCODING_PRESET,
            "crf": ENCODING_CRF,
            "pixel_format": ENCODING_PIXEL_FORMAT,
            "threads": ENCODING_THREADS,
            "x264_params": ENCODING_X264_PARAMS,
            "color": ENCODING_COLOR,
            "movflags": ENCODING_MOVFLAGS,
            "creation_time": ENCODING_CREATION_TIME,
            "audio": False,
        },
    }


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    output_root: Path
    repository_root: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False
    allow_fixture_source: bool = False

    def __post_init__(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"raw_root is not a directory: {self.raw_root}")
        if not self.repository_root.is_dir():
            raise ValueError(
                f"repository_root is not a directory: {self.repository_root}"
            )
        if self.formal and self.allow_fixture_source:
            raise ValueError("formal generation forbids fixture source counts")
