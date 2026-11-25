TASK_ID = "Task_182"
TASK_NAME = "first_frame_guided_single_object_video_segmentation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.4.2"

SOURCE_DATASET = "FudanCVL/MOSEv2"
SOURCE_REVISION = "24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704"
RAW_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_182_first_frame_guided_single_object_video_segmentation/mosev2"
)

PROMPT = (
    "Track the object indicated by the cyan-green overlay in the first frame. "
    "In every frame where it is visible, highlight that same object with the same "
    "cyan-green translucent overlay; when it is not visible, leave the original "
    "RGB frame unchanged."
)

PRESENTATION_FPS = 10
TARGET_WINDOW_FRAMES = 81
BOUNDARY_SEARCH_RADIUS_FRAMES = 20
MIN_SPLIT_WINDOW_FRAMES = 61
MAX_SPLIT_WINDOW_FRAMES = 101
MARKER_RGB = (0, 255, 170)
MARKER_ALPHA = 0.48
MARKER_OUTLINE_RADIUS = 3
EXPECTED_TRAIN_VIDEOS = 3_666
EXPECTED_SOURCE_OBJECT_TRACKS = 7_631
EXPECTED_STRUCTURAL_CANDIDATES = 9_329
EXPECTED_ELIGIBLE_TRACKS = 7_365
EXPECTED_ELIGIBLE_SOURCE_FRAMES = 519_098
EXPECTED_ELIGIBLE_CANDIDATES = 8_427
EXPECTED_CANDIDATE_INVENTORY_SHA256 = (
    "80a8bcccddb8c2be806d820183045baf70c6bcdaea1be7ef75c0fe9585f224f0"
)
INGEST_COMPLETE_SHA256 = (
    "c34467ccff37b5b0d364da59cc26dc770d09625e47db643f550e774ab91c82ea"
)

META_TRAIN = {
    "uri": f"{RAW_ROOT}/source_snapshot/meta_train.json",
    "filename": "meta_train.json",
    "bytes": 7_306_942,
    "sha256": "f8ac45f8563f22588ca0e275cbd04c307346db5a46d7a11fdd2b3ff1eaebbec2",
    "version_id": "ealJ0bHie9cdN722e9c8N8DXTZqmbDEM",
}

TRAIN_ARCHIVE_PARTS = (
    {
        "uri": f"{RAW_ROOT}/source_snapshot/train.tar.gz.aa",
        "filename": "train.tar.gz.aa",
        "bytes": 21_474_836_480,
        "sha256": "d1bdbd3e7a665b63aaf90db87f1a4e1133430e1c23b5bf86e110e8807688bfe5",
        "version_id": "ABZrpPicO7XQrbA09gfgfW0jAeV5ToRp",
    },
    {
        "uri": f"{RAW_ROOT}/source_snapshot/train.tar.gz.ab",
        "filename": "train.tar.gz.ab",
        "bytes": 21_474_836_480,
        "sha256": "a9baa1c92ec4be37efdf8a054e93fc8107e28223b8ff313d24a59b8c3fe4a87c",
        "version_id": "DGrCo86h6CnOHEFSGltmnFVl2h8dUVke",
    },
    {
        "uri": f"{RAW_ROOT}/source_snapshot/train.tar.gz.ac",
        "filename": "train.tar.gz.ac",
        "bytes": 15_035_806_516,
        "sha256": "ef8abb89a35267a74c1a9f3c6b00079e2ee9e344cd9dad98d062e5a072c97899",
        "version_id": "22JNq3my3atSvh4yijp4tSakt3qqvqjG",
    },
)
