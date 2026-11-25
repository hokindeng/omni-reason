"""Frozen Task 222 full-source and rendering contract."""

TASK_ID = "Task_222"
TASK_NAME = "vision_to_tactile_video_prediction"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "2.1.0"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_222_vision_to_tactile_video_prediction_data-pipeline/"
)

# Exact identities from the completed non-overwriting canonical Raw publication.
RAW_ARCHIVES = {
    "seen": {
        "uri": f"{RAW_PREFIX}upstream/complete/data_seen.zip",
        "bytes": 351_989_937_500,
        "sha256": "7a100d326469ca71ad5045c73680d9d7da7c125e417f0c9102005a8120135eb4",
        "version_id": ".Yo6VyBHCvlaeIMz8oxt9zoE0qRHPNxq",
        "etag": "9d460fe7e1f8076002efef444b66541e-5246",
    },
    "unseen": {
        "uri": f"{RAW_PREFIX}upstream/complete/data_unseen.zip",
        "bytes": 89_342_849_040,
        "sha256": "8d1ad59607de431f548eb4b32eb824e404e0139f364fe863644bf7f755449087",
        "version_id": "iwm.Bayrvwe7LRovukQs832XOcHNk3_7",
        "etag": "36274b57a50277919aaca3a33be39fa8-5326",
    },
}

SOURCE_CENSUS = {
    "uri": f"{RAW_PREFIX}manifests/task222-full-source-census.json",
    "bytes": 3_773_760,
    "sha256": "84d46e488e19589c33613dc268ba2a7460b5ac82c7ed9140db59581de2a5e214",
    "version_id": "9CXb6pzbwArQ9sxgjpaurtMf45A6ovCm",
    "etag": "53e333a0a03b4ee95f399770c95434b1",
}

UPSTREAM_REPOSITORY = "https://github.com/YunzhuLi/VisGel"
UPSTREAM_COMMIT = "b502e37861b722168f0e52f3fb664b10fd869d0a"
EXPECTED_SAMPLE_COUNT = 12_500
EXPECTED_PAIRED_FRAMES = 3_170_795
FPS = 20
VISION_SIZE = (768, 512)
TOUCH_SIZE = (900, 720)

# Fail closed when the paired GelSight target has no review-visible deformation.
# Scores are mean absolute decoded-pixel differences from frame0000.
TARGET_DEFORMATION_ACTIVE_SCORE = 1.0
TARGET_DEFORMATION_MIN_ACTIVE_FRAMES = 12
TARGET_DEFORMATION_MIN_MAX_SCORE = 2.0
TARGET_DEFORMATION_AUDIT_SIZE = (180, 144)
TARGET_DEFORMATION_CENSUS_SHA256 = (
    "4cfac9bfcc3f82d61c240bf8c254b636a3c8be349b1e59850b0dd65e62cc6668"
)

PROMPT = (
    "Generate a GelSight tactile video that matches the input video in duration "
    "and remains synchronized throughout the interaction."
)
SOURCE_SEMANTIC_ANNOTATIONS = {
    "contact_object": None,
    "contact_method": None,
    "contact_process": None,
    "availability": "not-provided-by-official-release",
}


def prompt_for() -> str:
    return PROMPT
