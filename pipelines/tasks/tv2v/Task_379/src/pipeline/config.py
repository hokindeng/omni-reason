"""Frozen Task 379 identity, source, selection, and rendering configuration."""

from __future__ import annotations

TASK_ID = "Task_379"
TASK_NAME = "sar_guided_multitemporal_satellite_cloud_removal"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

DATASET_NAME = "SEN12MS-CR-TS official test/holdout release"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_379_sar_guided_multitemporal_satellite_cloud_removal_data-pipeline"
)
RAW_MANIFEST_URI = (
    f"{RAW_PREFIX}/manifests/2026-09-01_task379-gate-b-raw-intake-manifest.json"
)
RAW_MANIFEST_SHA256 = "0dd07bc891e8ba4a11b16f0a8080e77c3d02aa3b9962881bf33a3dcaee351d82"
OFFICIAL_TEST_RECORD = "https://mediatum.ub.tum.de/1659251"
OFFICIAL_TEST_DOI = "10.14459/2022mp1659251"
OFFICIAL_TOOLBOX = "https://github.com/PatrickTUM/SEN12MS-CR-TS"
OFFICIAL_TOOLBOX_COMMIT = "2af933422f58fdfd6fc826ba3a827b288aad36fb"
LICENSE = "CC BY 4.0"

REGION_ROIS = {
    "africa": (("ROIs2017", "32"), ("ROIs2017", "140")),
    "america": (("ROIs1158", "106"), ("ROIs1970", "132")),
    "asiaEast": (
        ("ROIs1868", "73"),
        ("ROIs1868", "119"),
        ("ROIs1970", "139"),
    ),
    "asiaWest": (("ROIs1868", "100"),),
    "europa": (
        ("ROIs2017", "63"),
        ("ROIs2017", "103"),
        ("ROIs2017", "108"),
        ("ROIs1868", "142"),
        ("ROIs1970", "20"),
    ),
}
ROI_TO_REGION = {
    roi: region for region, values in REGION_ROIS.items() for roi in values
}
REGION_ORDER = tuple(REGION_ROIS)

TIMEPOINTS = tuple(range(30))
EXPECTED_ROI_PATCHES = {
    ("ROIs2017", "32"): 238,
    ("ROIs2017", "140"): 270,
    ("ROIs1158", "106"): 238,
    ("ROIs1970", "132"): 270,
    ("ROIs1868", "73"): 240,
    ("ROIs1868", "119"): 300,
    ("ROIs1970", "139"): 270,
    ("ROIs1868", "100"): 300,
    ("ROIs2017", "63"): 315,
    ("ROIs2017", "103"): 345,
    ("ROIs2017", "108"): 300,
    ("ROIs1868", "142"): 315,
    ("ROIs1970", "20"): 315,
}
EXPECTED_REGION_PATCHES = {
    region: sum(EXPECTED_ROI_PATCHES[roi] for roi in rois)
    for region, rois in REGION_ROIS.items()
}
EXPECTED_PATCHES = sum(EXPECTED_REGION_PATCHES.values())
EXPECTED_S1_FILES = EXPECTED_PATCHES * len(TIMEPOINTS)
EXPECTED_S2_FILES = EXPECTED_PATCHES * len(TIMEPOINTS)

FRAME_COUNT = 6
FPS = 1.0
PATCH_SIZE = 256
INPUT_WIDTH = PATCH_SIZE * 2
TARGET_WIDTH = PATCH_SIZE * 2
HEIGHT = PATCH_SIZE
NATIVE_CLOUD_THRESHOLD = 0.2
MAX_NATIVE_CLOUD_FRACTION = 0.15
MAX_REGISTRATION_OFFSET_PIXELS = 1.0
MAX_REGISTRATION_RESOLUTION_RELATIVE_DIFFERENCE = 0.001
SYNTHETIC_CLOUD_TARGET_FRACTIONS = (0.30, 0.40, 0.50, 0.60, 0.45, 0.35)
SYNTHETIC_CLOUD_RECIPE = "multiscale-gaussian-quantile-v1"
SYNTHETIC_CLOUD_CHANGED_PIXEL_DELTA = 12
MIN_SYNTHETIC_CLOUD_RESTORATION_MAE = 8.0
MIN_SYNTHETIC_CLOUD_CHANGED_FRACTION = 0.20
FROZEN_INVALID_SOURCE_RASTER_EXCLUSIONS = {
    1556: {
        "source_id": "asiaEast/ROIs1970/139/patch-0",
        "relative_path": (
            "s1_asiaEast_test/ROIs1970/139/S1/2/"
            "s1_ROIs1970_139_ImgNo_2_2018-02-03_patch_0.tif"
        ),
        "reason": "non-finite-selected-sentinel-1-raster-pixels",
    }
}

PROMPT = (
    "Remove the synthetic cloud cover from the right-hand Sentinel-2 panel at "
    "every time step, using the aligned left-hand Sentinel-1 SAR panel as "
    "weather-robust guidance. Return the same two-panel layout in chronological "
    "order: preserve the SAR panel unchanged on the left and place the "
    "corresponding cloud-free true-color Sentinel-2 observation on the right. "
    "Preserve the land surface, geometry, seasonal content, frame count, and "
    "time order; do not transfer SAR colors into the optical panel or invent "
    "new terrain."
)
