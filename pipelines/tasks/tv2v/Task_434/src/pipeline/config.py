"""Immutable Gate A contract constants for Task 434."""

from datetime import datetime, timezone

TASK_ID = "Task_434"
TASK_NAME = "dual_ir_satellite_to_radar_video_translation"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
PIPELINE_NAME = "task434-sevir-dual-ir-to-vil"
PIPELINE_VERSION = "0.3.5-gate-b-prompt"
# Exact Prompt bytes are part of the render contract. This clarification keeps
# the media transforms, but requires newly bound Prompt/run/review evidence.
RENDER_CONTRACT_VERSION = "0.3.5-gate-b-prompt"

DATASET_NAME = "SEVIR"
PUBLIC_CATALOG_URI = "s3://sevir/CATALOG.csv"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_434_dual_ir_satellite_to_radar_video_translation_data-pipeline/"
)
# Gate B must not generate from a merely path-compatible local tree.  These
# reviewed trust roots bind the complete canonical acquisition receipt and its
# receipt-bound Raw inventory.  Production CLIs require exact equality; local
# tests inject canonical fixture digests through Python APIs only.
FROZEN_RAW_ACQUISITION_RECEIPT_SHA256 = (
    "8b0a79a915cb8f4d934be053ed9eaeb75414cdfe4f820bd2f46562a4445c859d"
)
FROZEN_RAW_INVENTORY_SHA256 = (
    "35f595d26c11349dd97feb60211e7854f1457075261cee2102ab0a0ae48c60c7"
)
CATALOG_SHA256 = "3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57"
CATALOG_BYTES = 33_838_047

MODALITIES = ("ir069", "ir107", "vil")
FOOTPRINT_FIELDS = ("llcrnrlat", "llcrnrlon", "urcrnrlat", "urcrnrlon")
FOOTPRINT_DECIMAL_PLACES = 8
EXPECTED_GEOMETRY = {
    "ir069": (192, 192),
    "ir107": (192, 192),
    "vil": (384, 384),
}
EXPECTED_PATCH_METERS = (384_000.0, 384_000.0)
FULL_EVENT_FRAMES = 49
PHYSICAL_FRAME_CADENCE_MINUTES = 5
PLAYBACK_FPS = 5
TARGET_DISPLAY_SCALE = 2
UTC_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
TEST_BOUNDARY_UTC = datetime(2019, 6, 1, tzinfo=timezone.utc)

# The source HDF5 IR tensors use signed integer hundredths of a degree Celsius.
# These display limits are the upstream SEVIR viewing ranges expressed in the
# stored units.  Task 434 deliberately uses one self-contained, deterministic
# cold-white grayscale LUT rather than a matplotlib runtime colormap.
IR_DISPLAY_RANGES_ENCODED = {
    "ir069": (-8_000, -1_000),
    "ir107": (-7_000, 2_000),
}
IR_STORAGE_CELSIUS_PER_UNIT = 0.01
IR_LUT_DEFINITION = "index i -> RGB(i,i,i), i=0..255; cold maps to 255"
IR_LUT_SHA256 = "72432263dbfe17abc40ed269f24c7a344e077e3671007dfc8a2f3851f8193dc2"
IR_FILL_POLICY = (
    "reject masked or non-finite arrays; accepted catalog rows require "
    "pct_missing=0; finite out-of-display-range values clip to an endpoint"
)

# The VIL rendering contract is copied into this task so isolated generation
# does not import another task.  The provenance binding makes any later change
# to Task 242 visible instead of silently altering Task 434 media.
VIL_TASK242_SOURCE_COMMIT = "b90d54cfeaa9cc8dbe8135c724f3a172dfdedbda"
VIL_TASK242_SOURCE_PATH = (
    "pipelines/ready/Task_242_radar_precipitation_nowcasting_data-pipeline/"
    "src/pipeline/render.py"
)
VIL_TASK242_SOURCE_SHA256 = (
    "03c87df10e877aa50c583f9477fb148c851b1a13062b2d927bbc8ebd27484776"
)
VIL_PALETTE_COLORS = (
    (77, 77, 77),
    (77, 77, 77),
    (40, 190, 40),
    (25, 150, 25),
    (10, 105, 10),
    (10, 75, 10),
    (245, 245, 0),
    (237, 172, 0),
    (240, 110, 0),
    (160, 0, 0),
    (231, 0, 255),
)
VIL_PALETTE_BOUNDARIES = (16, 31, 59, 74, 100, 133, 160, 181, 219, 255)
VIL_PALETTE_SEARCH_SIDE = "right"
VIL_FILL_POLICY = (
    "reject masked, non-finite, non-integral, or out-of-[0,255] encoded values"
)

PROMPT = (
    "Estimate the corresponding NEXRAD vertically integrated liquid (VIL) radar "
    "sequence from this 49-frame SEVIR satellite video. Each frame shows the same "
    "384 km by 384 km area in two panels: IR069 water-vapor imagery on the left "
    "and IR107 infrared-window imagery on the right. Both use linear grayscale "
    "brightness temperature, with colder values shown brighter. IR069 maps "
    "-80 degrees C to white and -10 degrees C to black; IR107 maps -70 degrees C "
    "to white and +20 degrees C to black. Values outside these ranges are clipped. "
    "Generate one square radar video with 49 frames at 5 fps (9.8 seconds), "
    "preserving the input's spatial orientation and footprint. Each output frame "
    "estimates the paired radar observation at the same source frame index; "
    "this is sensor translation, not future forecasting. Source observations "
    "are nominally five minutes apart; paired sensors need not have identical "
    "acquisition timestamps. Render VIL on a 384 by 384 grid, displayed at "
    "768 by 768 by repeating each cell as a 2 by 2 block. Use these fixed RGB "
    "colors for integer SEVIR-encoded VIL values: 0-30 -> #4D4D4D; "
    "31-58 -> #28BE28; 59-73 -> #199619; 74-99 -> #0A690A; "
    "100-132 -> #0A4B0A; 133-159 -> #F5F500; 160-180 -> #EDAC00; "
    "181-218 -> #F06E00; 219-254 -> #A00000; 255 -> #E700FF. "
    "These are encoded VIL values, not rainfall rates. Output only the radar "
    "sequence, without text, timestamps, or legends."
)
