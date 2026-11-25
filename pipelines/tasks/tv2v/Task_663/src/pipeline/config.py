"""Frozen Task 663 source and transform contract."""

TASK_ID = "Task_663"
TASK_NAME = "robot_trajectory_gap_completion"
VERSION = "0.1.0"

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_KEY = "raw/taxonomy/Task_72_73_bridgedata_scripted/scripted_6_18.zip"
RAW_URI = f"s3://{RAW_BUCKET}/{RAW_KEY}"
RAW_VERSION_ID = "3PW33nJI.hkCVDltvnP_O9GS_OhOBh7l"
RAW_ETAG = "1e16e9bb36c1c1a381f305768c988c9b-3870"
RAW_SIZE = 32_458_128_057
RAW_CHECKSUM_CRC32 = "LlYlRw==-3870"
ZIP_ENTRY_COUNT = 678_629
ZIP_CENTRAL_DIRECTORY_OFFSET = 32_338_720_869
ZIP_CENTRAL_DIRECTORY_SIZE = 119_407_090
ZIP_CENTRAL_DIRECTORY_SHA256 = "fcfd1c026790771447a9ec5a09665a900fa2eeffb57d3120c3fe8cb0b9938cd0"
EXPECTED_TRAJECTORIES = 9_731
EXPECTED_IMAGES0 = 466_421
EXPECTED_SKILL_FAMILIES = 18
EXPECTED_ELIGIBLE_TRAJECTORIES = 9_525
EXPECTED_BLOCKED_TRAJECTORIES = 206

CAMERA = "images0"
FPS = 5
GAP_START_FRACTION = 0.4
GAP_END_FRACTION = 0.6
MIN_FRAMES = 20
PILOT_SAMPLE_COUNT = 8

CONFIG = {
    "dataset": "BridgeData V2 scripted",
    "source_scope": "official scripted_raw archive shared with Task_72 and Task_73",
    "camera": CAMERA,
    "candidate_unit": "one complete images0 trajectory",
    "candidate_order": "lexical trajectory prefix",
    "gap": "[floor(0.4*T), ceil(0.6*T))",
    "gap_fill": "neutral-gray RGB frames",
    "fps": FPS,
    "encoding": "libx264-qp18-yuv420p-all-intra-no-audio",
    "outside_gap_relation": "decoded Input equals decoded Target frame-by-frame",
    "prompt_language_claim": "none; skill family is provenance, not publisher language",
    "pilot": "eight deterministic distinct-family representatives",
}
