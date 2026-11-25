"""Frozen Task 360 constants."""

TASK_ID = "Task_360"
TASK_NAME = "satellite_building_lifecycle_tracking"
PIPELINE_NAME = "Task_360_satellite_building_lifecycle_tracking_data-pipeline"
PIPELINE_VERSION = "0.1.0"
MODALITY = "v2v"

SOURCE_DATASET = "SpaceNet 7 Multi-Temporal Urban Development"
SOURCE_SPLIT = "train"
SOURCE_ARCHIVE_URI = (
    "s3://spacenet-dataset/spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz"
)
SOURCE_ARCHIVE_BYTES = 9161814623
SOURCE_ARCHIVE_SHA256 = (
    "00a4c862a78da923100c59679db0917b60defbeb7d16ab44a65798b645a775bf"
)
SOURCE_LICENSE = "CC BY-SA 4.0"

PROMPT = (
    "Track building lifecycle changes across this monthly satellite sequence. "
    "Outline each confirmed newly constructed building in green from the month "
    "it first appears, show each confirmed demolished building in red at its "
    "last known footprint after it disappears, do not mark unchanged buildings, "
    "and keep everything else unchanged. Do not draw a lifecycle outline in "
    "frames where the corresponding building footprint is obscured or invalid; "
    "treat those observations as unknown rather than evidence of absence."
)

GRID_SIZE = 4
SOURCE_CROP_SIZE = 256
OUTPUT_SIZE = 512
FPS = 2
MIN_FOOTPRINT_AREA = 4.0
MIN_CLEAR_OBSERVATIONS = 3
CONFIRMATION_WINDOW = 4
UDM_BAD_VALUE = 255
UDM_OVERLAP_THRESHOLD = 0.25
MAX_EVENTS_PER_TILE = 80
CONSTRUCTION_COLOR = (0, 255, 80)
DEMOLITION_COLOR = (255, 45, 45)
OUTLINE_WIDTH = 5
VIDEO_CRF = 10
