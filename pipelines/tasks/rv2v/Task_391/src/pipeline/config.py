TASK_ID = "Task_391"
TASK_NAME = "language_grounded_multi_object_grasp_video_generation"
PIPELINE_VERSION = "1.0.0"
SOURCE_DATASET = "DexYCB-20210415"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_391_language_grounded_multi_object_grasp_video_generation_data-pipeline"
)
GATE_B_RAW_SUBJECT = "20200709-subject-01"
GATE_B_RAW_URI = (
    f"{RAW_PREFIX}/payloads/archives/{GATE_B_RAW_SUBJECT}.tar.gz"
)
GATE_B_RAW_VERSION_ID = "SaRumT1JO4H05GHEiTH6Ufj0x2esP8WZ"
GATE_B_RAW_BYTES = 12_412_314_463
GATE_B_RAW_SHA256 = (
    "ce44e97a7567f7fb128b474ae33f327715314956a1c7b24cb08b08bc51cf4303"
)
GATE_B_SOURCE_INVENTORY_SHA256 = (
    "8bd8ac3fe8fa38be24df841cf056a465f4c25967296da1d0d6215516d7855645"
)
GATE_B_SOURCE_INVENTORY_VERSION_ID = "sNlWUUI_b1dQm9x0675KlzPNnC4_3hPp"
GATE_B_SOURCE_INVENTORY_URI = (
    f"{RAW_PREFIX}/manifests/source-inventory/"
    f"{GATE_B_SOURCE_INVENTORY_SHA256}.json"
    f"?versionId={GATE_B_SOURCE_INVENTORY_VERSION_ID}"
)
VALIDATION_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/validation/"
    "Task_391_language_grounded_multi_object_grasp_video_generation"
)
FINAL_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_391_language_grounded_multi_object_grasp_video_generation/"
)

SUBJECTS = (
    "20200709-subject-01",
    "20200813-subject-02",
    "20200820-subject-03",
    "20200903-subject-04",
    "20200908-subject-05",
    "20200918-subject-06",
    "20200928-subject-07",
    "20201002-subject-08",
    "20201015-subject-09",
    "20201022-subject-10",
)
SERIALS = (
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010",
)
YCB_NAMES = {
    1: "master chef can",
    2: "cracker box",
    3: "sugar box",
    4: "tomato soup can",
    5: "mustard bottle",
    6: "tuna fish can",
    7: "pudding box",
    8: "gelatin box",
    9: "potted meat can",
    10: "banana",
    11: "pitcher base",
    12: "bleach cleanser",
    13: "bowl",
    14: "mug",
    15: "power drill",
    16: "wood block",
    17: "scissors",
    18: "large marker",
    19: "large clamp",
    20: "extra large clamp",
    21: "foam brick",
}

# Model-visible language deliberately avoids publisher catalog and product names.
# These stable descriptions identify appearance without exposing publisher
# catalog names, coordinates, or image position.
YCB_VISUAL_DESCRIPTIONS = {
    1: "blue cylindrical food can",
    2: "large red rectangular food box",
    3: "white-and-yellow rectangular food box",
    4: "red cylindrical food can",
    5: "yellow squeeze bottle",
    6: "small blue cylindrical food can",
    7: "small white rectangular food box",
    8: "small red rectangular food box",
    9: "small blue rectangular metal can",
    10: "yellow banana",
    11: "blue plastic pitcher",
    12: "tall white plastic bottle",
    13: "red bowl",
    14: "red mug",
    15: "orange-and-black power drill",
    16: "plain rectangular wooden block",
    17: "pair of scissors",
    18: "large dark marker",
    19: "large orange-and-black clamp",
    20: "extra-large orange-and-black clamp",
    21: "red rectangular foam block",
}

INPUT_FRAMES = 16
TARGET_FRAMES = 56
REFERENCE_FRAMES = INPUT_FRAMES
REFERENCE_PATH = "reference/alternate_view.mp4"
FPS = 30
WIDTH = 512
HEIGHT = 384
TARGET_START_FRAME = INPUT_FRAMES
MIN_LIFT_ONSET_FRAME = 24
MODERATE_LIFT_MAX_METERS = 0.25
MOTION_THRESHOLD_METERS = 0.020
MOTION_SUSTAIN_FRAMES = 5
BASELINE_FRAMES = 15
MIN_TARGET_PIXELS = 400
MIN_DISTRACTOR_PIXELS = 250
MIN_DISTRACTORS = 2
HAND_SEGMENTATION_ID = 255
MIN_HAND_SELECTION_AREA_GAP_PIXELS = 20.0
MIN_HAND_TARGET_GAP_PIXELS = 20.0
CONTACT_GAP_PIXELS = 2.0
CONTACT_SUSTAIN_FRAMES = 3
MAX_TARGET_PROXIMITY_ADVANTAGE_PIXELS = 40.0
MIN_RGB_MEAN = 20.0
MAX_RGB_MEAN = 235.0
MIN_RGB_CONTRAST = 10.0
MIN_REFERENCE_COMPLEMENTARITY = 0.05
