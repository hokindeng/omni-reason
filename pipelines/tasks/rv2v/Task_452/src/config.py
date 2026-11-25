"""Frozen Task 452 constants."""

TASK_ID = "Task_452"
TASK_NAME = "reference_guided_analogical_chess_puzzle_solving"
PIPELINE_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "1.0.0-gate-b"

RAW_BUCKET = "__OMNI_RV2V_BUCKET__"
RAW_KEY = (
    "raw/taxonomy/Task_452_reference_guided_analogical_chess_puzzle_solving_"
    "data-pipeline/source/lichess_db_puzzle_2026-08-02.csv.zst"
)
RAW_VERSION_ID = "cCX6GwfvOpzO_SVPMTUmt1Ja.0eD3y_C"
RAW_SHA256 = "a0ea9129c6b6434dfb34a9ac4ec660c9cfff22b2de465e01854f018fc847f073"
RAW_BYTES = 304_384_407
RAW_URI = f"s3://{RAW_BUCKET}/{RAW_KEY}?versionId={RAW_VERSION_ID}"

WIDTH = 512
HEIGHT = 512
FPS = 12
NUM_FRAMES = 48
FULL_PAIR_CAP = 100_000
VALIDATION_UNITS = 8
MIN_PLAYS = 50
MAX_RATING_GAP = 100
MAX_SOLUTION_PLY_GAP = 2

# Concrete tactical mechanisms only. Outcome, phase, length, and opening tags
# are intentionally not allowed to determine analogy.
CONCRETE_MOTIFS = (
    "advancedPawn",
    "attraction",
    "capturingDefender",
    "clearance",
    "defensiveMove",
    "deflection",
    "discoveredAttack",
    "doubleCheck",
    "enPassant",
    "exposedKing",
    "fork",
    "hangingPiece",
    "interference",
    "kingsideAttack",
    "pin",
    "queensideAttack",
    "quietMove",
    "sacrifice",
    "skewer",
    "trappedPiece",
    "underPromotion",
    "xRayAttack",
    "zugzwang",
)
