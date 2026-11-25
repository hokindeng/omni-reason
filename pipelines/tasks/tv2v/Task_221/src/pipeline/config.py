TASK_ID = "Task_221"
TASK_NAME = "rigid_body_3d_velocity_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.4.0"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_221_rigid_body_3d_velocity_visualization_data-pipeline"
)
RAW_INVENTORY_SHA256 = "cdd7aa318f9ea138a1a350a615f9a96b7fa91cd5f661b5c89146fb17ada76d2f"
RAW_PAYLOAD_FILES = 4_918
RAW_PAYLOAD_BYTES = 442_819_174_487

VARIANTS = tuple(f"movi_{letter}" for letter in "abcdef")
SPLIT_COUNTS = {
    "movi_a": {"validation": 250, "train": 9_703},
    "movi_b": {"validation": 250, "train": 9_750},
    "movi_c": {"validation": 250, "train": 9_737, "test": 999},
    "movi_d": {"validation": 250, "train": 9_750, "test": 1_000},
    "movi_e": {"validation": 250, "train": 9_749, "test": 999},
    "movi_f": {"validation": 147, "train": 5_737},
}
SPLIT_ORDER = ("validation", "train", "test")
EXPECTED_SOURCE_UNITS = 58_821
SOURCE_QUALITY_RGB_MAX_THRESHOLD = 16
SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS = (
    1_407,
    4_041,
    8_307,
    16_143,
    18_027,
    20_757,
    20_955,
    24_063,
    27_621,
    35_652,
    43_482,
    50_003,
    52_372,
    52_667,
    54_887,
    54_997,
    57_722,
    57_911,
)
SOURCE_QUALITY_EXCLUDED_UNITS = len(SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS)
SOURCE_QUALITY_CENSUS_DIGEST = (
    "af392dee88c1294fdb07db19466c492042b03c7210657c43fab5cf0b0157ab16"
)
EXPECTED_FULL_UNITS = EXPECTED_SOURCE_UNITS - SOURCE_QUALITY_EXCLUDED_UNITS


def canonical_ordinal_from_source(source_ordinal: int) -> int:
    if source_ordinal in SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS:
        raise ValueError(f"source ordinal {source_ordinal} is quality-excluded")
    return source_ordinal - sum(
        excluded < source_ordinal
        for excluded in SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS
    )


FRAME_COUNT = 24
FPS = 12
SOURCE_SIZE = 128
DISPLAY_SIZE = 512
VISIBILITY_THRESHOLD = 20
MARKER_EDGE_MARGIN_SOURCE_PIXELS = 1.0

ORIGINAL_GATE_B_ORDINALS = (108, 133, 74, 3, 124, 29)
GATE_B_SOURCE_ORDINALS = (2_694, 133, 74, 3, 124, 29, 1_227, 1_395)
GATE_B_ORDINALS = tuple(
    canonical_ordinal_from_source(value) for value in GATE_B_SOURCE_ORDINALS
)
PRE_REPAIR_INCONSISTENT_CENTER_SOURCE_ORDINALS = (
    1_227, 2_871, 4_563, 10_539, 10_911, 14_679, 19_799,
    22_983, 25_181, 29_289, 48_977, 50_397, 56_201,
)
PRE_REPAIR_FALSE_NEGATIVE_SOURCE_ORDINALS = (
    5_415, 10_617, 12_015, 16_017, 21_417, 30_407, 36_207, 40_457,
)
PRE_REPAIR_PROJECTION_FAILURE_SOURCE_ORDINALS = (
    *PRE_REPAIR_INCONSISTENT_CENTER_SOURCE_ORDINALS,
    *PRE_REPAIR_FALSE_NEGATIVE_SOURCE_ORDINALS,
)
PRE_REPAIR_INCONSISTENT_CENTER_ORDINALS = tuple(
    canonical_ordinal_from_source(value)
    for value in PRE_REPAIR_INCONSISTENT_CENTER_SOURCE_ORDINALS
)
PRE_REPAIR_FALSE_NEGATIVE_ORDINALS = tuple(
    canonical_ordinal_from_source(value)
    for value in PRE_REPAIR_FALSE_NEGATIVE_SOURCE_ORDINALS
)
PRE_REPAIR_PROJECTION_FAILURE_ORDINALS = tuple(
    canonical_ordinal_from_source(value)
    for value in PRE_REPAIR_PROJECTION_FAILURE_SOURCE_ORDINALS
)
PRESENTATION_REGRESSION_ORDINALS = tuple(
    dict.fromkeys(
        (
            *GATE_B_ORDINALS,
            *PRE_REPAIR_PROJECTION_FAILURE_ORDINALS,
            canonical_ordinal_from_source(4_435),
        )
    )
)
FALLBACK_REGRESSION_ORDINALS = PRESENTATION_REGRESSION_ORDINALS

PROMPT = (
    "Preserve the input RGB video, its scene content, frame order, and timing. Count each rigid "
    "body's visible pixels from its official per-frame segmentation mask, not from the separate "
    "instances.visibility field. A body is annotation-eligible in a frame only when its mask "
    "occupies at least 20 source pixels and its selected center is at least 1 source pixel inside "
    "every image boundary, so the complete center marker remains visible. Assign a stable ID at "
    "the body's first annotation-eligible frame. Scan frames in time order; when multiple bodies "
    "first become eligible in the same frame, order their center points from left to right and "
    "then top to bottom. Use an official 2D center only "
    "when it is finite, on-screen, and within 0.05 normalized image distance of the centroid of "
    "that body's currently visible segmentation pixels; otherwise use that visible-segmentation "
    "centroid. At each resulting visible center, draw a "
    "filled circle of radius 4 output pixels with a 1-pixel black outline. Assign its fill color "
    "from this eight-color RGB palette by stable display ID: #1 gold RGB(255,205,70), #2 green "
    "RGB(95,220,135), #3 coral RGB(255,125,85), #4 light blue RGB(130,170,255), #5 purple "
    "RGB(205,130,255), #6 pink RGB(255,110,160), #7 teal RGB(80,220,210), and #8 pale yellow "
    "RGB(230,230,110). For display ID n, use palette position ((n - 1) modulo 8) + 1, so #9 "
    "repeats #1, #10 repeats #2, and so on. Connect each black label box to its center marker "
    "with a 2-output-pixel leader line in that ID color and outline the label box in the same "
    "color. Keep each assigned ID and marker color stable in later eligible frames and after "
    "temporary occlusion; draw no object glyph on frames where the body is too small or too close "
    "to an image boundary. Draw a cyan RGB(0,225,255) arrow showing the screen "
    "projection of its official world-frame 3D linear velocity, and a magenta RGB(255,75,220) "
    "projected angular-velocity axis with a rotation arc. Label each body with its stable ID, "
    "official linear-speed magnitude |v| in scene-units per second rounded to two decimal places, "
    "and official angular-speed magnitude |w| in radians per second rounded to two decimal places. "
    "Add a compact header naming the MOVi source variant and timestamp. Preserve source content "
    "outside the overlays. If no body has an annotation-eligible frame, add only that header and "
    "no object glyphs. Return a 512x512 H.264/yuv420p video at 12 fps with exactly 24 frames."
)
