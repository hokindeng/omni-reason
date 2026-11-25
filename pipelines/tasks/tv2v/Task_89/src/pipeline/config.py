from pathlib import Path

TASK_ID = "Task_89"
TASK_NAME = "piano_performance_to_score"
DATASET_NAME = "PianoVAM v1.1"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_89_piano_performance_to_score_data-pipeline"
VIDEO_PREFIX = "raw/taxonomy/Task_89_piano_performance_to_score_data-pipeline/PianoVAM/Video/"
MIDI_PREFIX = "raw/taxonomy/Task_89_piano_performance_to_score_data-pipeline/PianoVAM/MIDI/"
METADATA_KEY = "raw/taxonomy/Task_89_piano_performance_to_score_data-pipeline/PianoVAM/metadata.json"
ADMITTED_SPLITS = ("train", "ext-train", "valid", "test")
UPSTREAM_REVISION = "7aa9d7d8c061b7127cfd2fc6c3cd66bc441b94b8"
METADATA_SHA256 = "5b57e36914f18c36e3138c119c6c99dbe0fdaa90f18e79f5d323be0abd6d8dc7"
S3_METADATA_VERSION_ID = "Cb0kUxwu3mP44n85N1uyqQ.qYHjYCnUW"
SOURCE_SNAPSHOT = f"PianoVAM/PianoVAM_v1@{UPSTREAM_REVISION}"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_89_piano_performance_to_score"
OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/gate-b/Task_89_piano_performance_to_score")
WINDOW_SECONDS = 30.0
MIN_SECONDS = 5.0
FPS = 10
WIDTH = 960
HEIGHT = 540
LOOKAHEAD_SECONDS = 5.0
PREFLIGHT_WORKERS = 4
S3_TRANSFER_CONCURRENCY = 2
S3_TRANSFER_DOWNLOAD_ATTEMPTS = 10
S3_CLIENT_MAX_ATTEMPTS = 10
S3_ENDPOINT_URL = "https://s3.us-east-2.amazonaws.com"
S3_MAX_POOL_CONNECTIONS = 10
VIDEO_PROBE_ATTEMPTS = 1
VIDEO_PROBE_TIMEOUT_SECONDS = 30
PIPELINE_VERSION = "1.0.12-workflow-3.5"
PROMPT = "Generate the aligned scrolling symbolic piano-roll that represents the notes played in this piano performance window."
VALIDATION_ROOT = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}"


def validation_s3_uri(generation_run_id: str) -> str:
    if len(generation_run_id) != 64 or any(
        character not in "0123456789abcdef" for character in generation_run_id
    ):
        raise ValueError("generation run ID must be a lowercase SHA-256 digest")
    return f"{VALIDATION_ROOT}/runs/{generation_run_id}/gate-b"
