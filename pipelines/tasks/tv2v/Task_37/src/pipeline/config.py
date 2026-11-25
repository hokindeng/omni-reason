TASK_ID = "Task_37"
TASK_NAME = "crop_growth_intervention"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "8.6.0"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"
)

FPS = 8
NUM_FRAMES = 24
WIDTH = 512
HEIGHT = 288
TARGET_SAMPLE_COUNT = 1_000
ZERO_EXCEPTION_BASE_SAMPLE_COUNT = 930
VISIBLE_BASE_SAMPLE_COUNT = 926
CHRONOMAGIC_AUDITED_SAMPLE_COUNT = 147
CHRONOMAGIC_SAMPLE_COUNT = 0
FINAL_SAMPLE_COUNT = VISIBLE_BASE_SAMPLE_COUNT + CHRONOMAGIC_SAMPLE_COUNT

ALLOWED_REGIME_TYPES = (
    "controlled_lighting",
    "fertilization",
    "germination_conditions",
    "photoperiod",
    "controlled_watering",
    "sowing_seedling_development",
)

ALLOWED_PROMPT_CROPS = (
    "Arabidopsis",
    "Lima bean",
    "bean",
    "grass",
    "lentil",
    "mung bean",
    "pearl millet",
    "rapeseed",
    "tomato",
    "crop plant",
)
ALLOWED_RECORDED_CONDITIONS = (
    "a 16-hour daily photoperiod",
    "an 8-hour daily photoperiod",
    "controlled cellar lighting",
    "nutrient solution applied every 15 days after planting",
    "standard fluorescent growth-chamber lighting",
    "the recorded indoor germination conditions",
    "the recorded indoor growing conditions",
    "the recorded indoor sprouting conditions",
    "the recorded germination conditions",
    "water-sprayed petri-dish germination conditions",
    "watering maintained at 75% field capacity",
    "the recorded continuous time-lapse growing conditions",
)

MIN_MEAN_LUMA = 32.0
MAX_MEAN_LUMA = 245.0
MAX_BLACK_FRACTION = 0.90
MAX_WHITE_FRACTION = 0.90
MAX_SIDE_SSIM = 0.9990
MIN_SIDE_MAD = 0.10
MAX_FULL_SSIM = 0.9950
MIN_FULL_MAD = 0.25
MIN_SIDE_SPAN_SECONDS = 30 * 60
MIN_FULL_SPAN_SECONDS = 8 * 60 * 60
MIN_PROMPT_DAYS = 2
MIN_GERMPRED_PROMPT_DAYS = 1
MAX_INPUT_FIRST_GREEN_FRACTION = 0.06
MAX_HORTI_INPUT_FIRST_GREEN_FRACTION = 0.25
MIN_FULL_GREEN_DELTA = 0.04
MIN_FULL_GREEN_RATIO = 1.75
MIN_ENDPOINT_GREEN_DELTA = 0.025
MIN_MUNG_FULL_MAD = 20.0
MIN_GERMPRED_INPUT_FIRST_GERMINATED_COUNT = 3
MAX_GERMPRED_INPUT_FIRST_GERMINATED_COUNT = 5
MIN_GERMPRED_TARGET_GERMINATED_COUNT = 5
MIN_GERMPRED_TARGET_FIRST_TO_INPUT_LAST_AREA_RATIO = 1.5
MIN_GERMPRED_TARGET_LAST_TO_INPUT_LAST_AREA_RATIO = 2.0
MAX_GERMPRED_ADJACENT_CENTER_SHIFT = 35.0
