from __future__ import annotations

TASK_ID = "Task_22"
TASK_NAME = "speech_to_sign"
PIPELINE_NAME = "Task_22_speech_to_sign_data-pipeline"
PIPELINE_VERSION = "1.4.2"
SOURCE_DATASET = "How2Sign"
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
PRIMARY_ROOT = "raw/taxonomy/Task_8_sign_language_recognition_subtitling/How2Sign"
RECOVERY_ROOT = "raw/taxonomy/Task_22_speech_to_sign/How2Sign"

MANIFEST_KEYS = {
    "train": f"{PRIMARY_ROOT}/text/csv_1dUHSoefk9OxKJnHrHPX--I4tpm9QD0ok",
    "val": f"{PRIMARY_ROOT}/text/csv_1Vpag7VPfdTCCJSao8Pz14rlPfekRMggI",
    "test": f"{PRIMARY_ROOT}/text/csv_1AgwBZW26kFHS4CWNMQTCMPGkBPkH3qCu",
}
RECOVERY_MANIFEST_KEY = f"{RECOVERY_ROOT}/RECOVERY_MANIFEST.jsonl"
MISSING_EXCLUSIONS_KEY = f"{RECOVERY_ROOT}/RECOVERY_EXCLUSIONS.jsonl"
MEDIA_EXCLUSIONS_KEY = f"{RECOVERY_ROOT}/MEDIA_EXCLUSIONS.geometry-v1.jsonl"
EXPECTED = {
    "manifest": {"train": 31165, "val": 1741, "test": 2357},
    "primary": {"train": 14585, "val": 676, "test": 1024},
    "recovery": {"train": 29, "val": 0, "test": 2},
    "excluded": {"train": 16551, "val": 1065, "test": 1331},
    "eligible": {"train": 14614, "val": 676, "test": 1026},
}
EXPECTED_RECOVERY_EXCLUSION_OVERLAP = 13
EXPECTED_GEOMETRY_EXCLUSIONS = 30
PROMPT = (
    "Generate the signing performance that corresponds exactly to the visible English subtitle. "
    "Preserve the subtitle text and timing, and reveal the signer performing the matching sign language."
)

# These parameters are task semantics approved at Gate A.
WIDTH = 1280
HEIGHT = 720
CRF = 18
PRESET = "medium"
FONT_NAME = "DejaVu Sans"
FONT_SIZE = 38
MARGIN_V = 24
SUBTITLE_HORIZONTAL_MARGIN = 40
MAX_TOP_SUBTITLE_LINES = 4
MIN_SUBTITLE_EXPOSURE_SECONDS = 5 / 6
MAX_SUBTITLE_CHARACTERS_PER_SECOND = 20
