"""Task-wide rendering contract; changes require fresh Gate B evidence."""
TASK_ID = "Task_577"
TASK_NAME = "wild_sdg_synthetic_rgb_to_publisher_depth_pseudolabel_video"
VERSION = "0.1.0"
REVISION = "c2ed0a0e3b83c175303cc4d6c14fa87562b7f9c7"
RAW_PREFIX = f"raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/"
PROMPT = (
    "Convert the complete input video into a frame-aligned visualization of the publisher's "
    "estimated depth pseudolabels. Preserve the camera view, frame order, and timing. "
    "Use one fixed depth scale for the entire sequence, with nearer valid surfaces lighter "
    "and farther valid surfaces darker; show invalid depth in black. "
    "The visualization represents estimated relative depth appearance, not sensor ground truth.\n"
)
CONFIG = {
    "min_frames": 20, "min_seconds": 1.0,
    "minimum_frame_valid_fraction": 0.95,
    "depth_channel": "Z", "depth_dtype": "float16",
    "max_pixels": 16777216, "max_exr_bytes": 134217728,
    "scale_quantiles": [0.01, 0.99], "scale_sample_stride": 257,
    "max_scale_samples": 2000000,
    "mapping": "linear_depth_near254_far1_invalid0",
    "codec": "libx264", "crf": 18, "preset": "medium",
    "pixel_format": "yuv420p", "encoder_threads": 1,
    "pts_tolerance_seconds": 0.00001,
}
