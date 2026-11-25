"""Immutable Task 276 source and media contract."""

TASK_ID = "Task_276"
TASK_NAME = "video_scene_text_replacement"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}

PIPELINE_NAME = "task276-paired-scene-text-replacement"
PIPELINE_VERSION = "0.2.0"

HF_REPO_ID = "ViTeX-Bench/ViTeX-Dataset"
HF_REVISION = "995c6989ffb0d3779d7089c5064d4d792df47ff1"
SPLIT = "train"
VITEX_EXPECTED_RECORDS = 230
VTE_EXPECTED_RECORDS = 100
EXPECTED_RECORDS = VITEX_EXPECTED_RECORDS + VTE_EXPECTED_RECORDS
DATASET_NAME = "ViTeX-Dataset"
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_276_video_scene_text_replacement_data-pipeline/"
VTE_RAW_PREFIX = RAW_PREFIX + "vte-bench/"
VITEX_LICENSE = "CC BY 4.0"
VITEX_TARGET_PROVENANCE = "upstream-published-edited-video"

VTE_DATASET_ID = "MewtwoX23/VTE-Bench"
VTE_REVISION = "d4e4042b9de7b6861de2f3205e4dafe381deb21d"
VTE_SUBSET = "Synth"
VTE_DEMO_COUNT = 3
VTE_MIN_FRAMES = 10
VTE_TARGET_PROVENANCE = "upstream-published-paired-video"
VTE_LICENSE = "Apache-2.0"
VTE_MAX_ASSET_BYTES = 512 * 1024 * 1024
VTE_MAX_COHORT_BYTES = 4 * 1024 * 1024 * 1024
VTE_DOWNLOAD_DEADLINE_SECONDS = 20 * 60
VTE_REVIEWED_VISUAL_PROFILES = {
    ("96", "322e3971adf826a857fd7651573e73dcd8fa8d79f39dcd561513d6fb975b74e1"): {
        "scene": "two young people wearing VR headsets in a bright room",
        "motion": "two people dancing and gesturing while wearing headsets",
        "text_layout": "dark serif text centered along the upper edge",
        "style": "bright staged indoor lifestyle footage",
    },
    ("37", "867301ac4bad94e75d80f2208d32d5992bb1bb8c09cd56cbc60596c69f5e3878"): {
        "scene": "sunlit garden with a large tree and people",
        "motion": "people and foliage moving in a ground-level shot",
        "text_layout": "outlined light text across the lower center",
        "style": "natural outdoor footage",
    },
    ("26", "c1f33c8bd4127117d8c42fb166a390573366c38ba6e6bb3792a83254a51ad647"): {
        "scene": "aerial shoreline with sand, rocks, and surf",
        "motion": "overhead coastal camera motion with changing waves",
        "text_layout": "dark narrow text across the center",
        "style": "top-down aerial landscape footage",
    },
    ("83", "9a0d5800aa96dfff9e0d828b66308f973ab66a1d459beb90e71194ef42c01d14"): {
        "scene": "underwater diver above the seabed",
        "motion": "diver moving vertically through open water",
        "text_layout": "bold dark text across the upper center",
        "style": "blue underwater wide shot",
    },
}

WIDTH = 1280
HEIGHT = 720
FPS = 24
FRAMES = 120
