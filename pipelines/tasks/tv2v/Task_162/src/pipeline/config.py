TASK_ID = "Task_162"
TASK_NAME = "video_compression_artifact_removal"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"
PROMPT = "Remove video compression artifacts while preserving the original content and temporal consistency."
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_9_old_film_restoration_data-pipeline/REDS"
RAW_SOURCES = {
    "val": {
        "uri": f"{RAW_PREFIX}/val_sharp.zip",
        "sha256": "53f6ce4791ed3cfca747ff8982ba29b6e8b7cc1927eed742458f45ed93a1a279",
        "bytes": 4_273_865_704,
        "version_id": "o53CyIEWVRMJGYRYW5nz9daeUgFW0FLa",
        "sequence_count": 30,
    },
    "train": {
        "uri": f"{RAW_PREFIX}/train_sharp.zip",
        "sha256": "620294c1c3f23ed26c5ea228633770469c0b28e57d31eb41dc77deb401c6681b",
        "bytes": 34_261_573_976,
        "version_id": "3AMNRLQ2MyVPSVWUgWxRnPU0wp3qi2kx",
        "sequence_count": 240,
    },
}
FPS = 24
FRAME_COUNT = 60
WINDOW_STRIDE = 20
SOURCE_FRAME_COUNT = 100
CRF_STRATA = (28, 34, 40)
