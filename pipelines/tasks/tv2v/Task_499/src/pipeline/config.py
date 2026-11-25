"""Frozen Task_499 source and presentation contract."""

TASK_ID = "Task_499"
TASK_NAME = "hyperkvasir_endoscopy_finding_timeline_editing"
PIPELINE_VERSION = "0.3.0"
SOURCE_DATASET = "HyperKvasir annotated videos"
SOURCE_REPO = "https://github.com/simula/hyper-kvasir"
SOURCE_REVISION = "21cc366e78c0cb4e180a26a0e441d6c0d5171da9"
SOURCE_METADATA_URL = (
    "https://raw.githubusercontent.com/simula/hyper-kvasir/"
    f"{SOURCE_REVISION}/hyper-kvasir-video-metadata.csv"
)
SOURCE_METADATA_SHA256 = "fa4fbc25b9b0191a3aeafda210be3098619538d9a1aa6311f994f07cc508640e"
SOURCE_ARCHIVE_URL = "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-videos.zip"
SOURCE_ARCHIVE_ETAG = '"7009b2ebb-5a187c75d7140"'
SOURCE_ARCHIVE_LAST_MODIFIED = "Mon, 23 Mar 2020 16:03:41 GMT"
SOURCE_ARCHIVE_BYTES = 30074941115
SOURCE_ARCHIVE_SHA256 = "0158aa4a379f6363a323267976bc93bc92dad916a373802ad376fb58adc98728"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_499_hyperkvasir_endoscopy_finding_timeline_editing_data-pipeline/"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_499_hyperkvasir_endoscopy_finding_timeline_editing/"
EXPECTED_CANDIDATES = 373
TEMPORAL_VIEWS = ("complete", "early", "late")
EXPECTED_DATA_UNITS = EXPECTED_CANDIDATES * len(TEMPORAL_VIEWS)
EXPECTED_TECHNICAL_ID_MATCHES = 353
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
OUTPUT_FRAMES = 64
OUTPUT_FPS = 8.0
OUTPUT_CRF = 17
OUTPUT_PRESET = "medium"
OUTPUT_THREADS = 1
BAR_HEIGHT = 64


def frame_bounds(source_frames: int, temporal_view: str) -> tuple[int, int]:
    """Return inclusive deterministic source-frame bounds for one temporal view."""
    if source_frames <= 0:
        raise ValueError("source_frames must be positive")
    if temporal_view == "complete":
        return 0, source_frames - 1
    if temporal_view == "early":
        return 0, (source_frames - 1) // 2
    if temporal_view == "late":
        return source_frames // 2, source_frames - 1
    raise ValueError(f"unsupported temporal view: {temporal_view}")


def prompt_for(
    finding: str,
    location: str,
    temporal_view: str,
    selected_start_seconds: float,
    selected_end_seconds: float,
    complete_end_seconds: float,
) -> str:
    return (
        f"Preserve this uniformly sampled {temporal_view} endoscopy view, its frame order, and "
        "its 8 FPS "
        "playback timing. Add only a legible bottom information bar with exactly these "
        f"source-backed values: Finding: {finding}; Location: {location}; Temporal view: "
        f"{temporal_view}; Selected source interval: {selected_start_seconds:.1f}-"
        f"{selected_end_seconds:.1f}s; Original complete source interval: "
        f"0.0-{complete_end_seconds:.1f}s. Keep the sampled source content "
        "unchanged outside the bar and do not add any other label, diagnosis, or temporal claim."
    )

# Eight deterministic Gate B data-unit risks. Source ordinal maps to three consecutive units in
# complete/early/late order. The set covers all view types, first/final census boundaries,
# shortest/repeated sampling, explicit location, out-of-patient privacy, poor quality, and longest.
GATE_B_ORDINALS = (0, 1, 75, 145, 650, 924, 1019, 1118)
