from pathlib import Path

TASK_ID = "Task_423"
TASK_NAME = "humanoid_foot_contact_slip_visualization"
PIPELINE_NAME = f"{TASK_NAME}_data_pipeline"
PIPELINE_VERSION = "0.3.0"

DATASET_NAME = "CMU Motion Capture Database"
SOURCE_ARCHIVE_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_423_humanoid_foot_contact_slip_visualization_data-pipeline/"
    "cmu-mocap/allasfamc.zip"
)
SOURCE_ARCHIVE_VERSION = "Zr9cJ3AGY_ucGgeV221a4IoBX_QSqoqY"
SOURCE_ARCHIVE_BYTES = 1_083_549_385
SOURCE_ARCHIVE_SHA256 = "4b0fc3a7ba3cbb2aa23948b4cefe7efa45edf864b2b5e00713659a4f2144a591"
SOURCE_INVENTORY_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_423_humanoid_foot_contact_slip_visualization_data-pipeline/"
    "_manifests/cmu-source-inventory.json"
)
SOURCE_INVENTORY_VERSION = "5wi6oAGF8z.wYCoCbjTSQniiRl.aBE80"
SOURCE_INVENTORY_SHA256 = "3c54d7b69470deca84e4c90d58fa86336994793afc4450902ebb1cda16744a34"
SOURCE_LICENSE = "CMU Mocap FAQ redistribution grant"

WINDOW_SIZE = 600
STRIDE = 600
MIN_FRAMES = 120
EXPECTED_ASF_MEMBERS = 112
EXPECTED_AMC_MEMBERS = 2_514
EXPECTED_CANDIDATES = 7_717
FPS = 120
WIDTH = 768
HEIGHT = 512

# Scale-normalized thresholds make labels comparable across CMU subjects.
CONTACT_HEIGHT_FRACTION = 0.03
CONTACT_VERTICAL_SPEED_HEIGHTS_PER_SECOND = 0.80
SLIP_SPEED_HEIGHTS_PER_SECOND = 1.50
SLIP_SPEED_MAD_MULTIPLIER = 3.0
TRAIL_FRAMES = 20

OVERLAY_ENCODING = {
    "left_foot": "cyan",
    "right_foot": "orange",
    "swing": "hollow-ring-at-foot",
    "contact": "filled-pad-on-estimated-ground",
    "support": "yellow-ground-segment-or-single-contact-halo",
    "body_center_proxy": "magenta-body-diamond-and-ground-cross-with-guide",
    "slip": "red-ground-trail",
}

OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/task423")
PROMPT = (
    "Overlay the estimated ground as a visible horizontal band. Mark left-foot contact with a "
    "cyan filled pad and right-foot contact with an orange filled pad; use a hollow ring when "
    "either foot is in swing. Connect active contacts with a yellow support segment, or show a "
    "yellow halo for single-foot support. Project the kinematic body-center proxy onto the ground "
    "as a magenta cross connected by a magenta guide line. When a contacting foot slides, draw a "
    "red trailing path. Preserve the humanoid motion, framing, frame order, and native 120 FPS timing."
)
