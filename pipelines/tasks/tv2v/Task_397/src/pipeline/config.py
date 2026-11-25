TASK_ID = "Task_397"
TASK_NAME = "facepulse_trace"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"

SOURCE_REPOSITORY = "Bgeorge/mcd_rppg"
SOURCE_REVISION = "929fb19c5ff2b5c8ed64a7c3a123744346674e88"
SOURCE_ROSTER_SHA256 = (
    "6c34e8c6520ba11bdaf82d3a316f22cce0efa4cf867d20036a000b696c5ef4ac"
)
EXPECTED_CANDIDATES = 3_600
EXPECTED_SOURCE_FILES = 7_200
EXPECTED_SOURCE_BYTES = 130_062_300_518

RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_397_facepulse_trace_data-pipeline"
FINAL_PREFIX = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_397_facepulse_trace"

STATE_ORDER = ("before", "after")
CAMERA_ORDER = ("FullHDwebcam", "IriunWebcam", "USBVideo")
START_SECONDS = 10.0
CLIP_SECONDS = 5.0
PANEL_HEIGHT_RATIO = 1 / 3
GATE_B_ORDINALS = (0, 601, 1202, 1803, 2404, 3005, 3594, 3599)

PROMPT = (
    "Keep the entire face video, person identity, appearance, expression, pose, motion, camera "
    "view, frame order, and timing unchanged. Fill only the empty lower trace panel with the "
    "dataset-synchronized ground-truth finger PPG waveform for this exact clip. Show the complete "
    "clip waveform dimly, highlight the elapsed waveform in cyan, and place a white cursor and "
    "current-point marker at the current frame so the trace advances in lockstep with the video. "
    "Do not add a heart-rate number, infer a diagnosis, expose any other health measurement, or "
    "alter the face-video region. Return H.264/yuv420p video with exactly the Input dimensions, "
    "FPS, frame count, and duration."
)
