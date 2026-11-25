"""Frozen Task_408 analytical scene and render configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_408"
TASK_NAME = "buoyancy_float_sink_prediction"
PIPELINE_NAME = "task408-analytic-buoyancy-renderer"
PIPELINE_VERSION = "0.2.1"
EXPECTED_FULL_SAMPLES = 10_000
LEGACY_POPULATION_SAMPLES = 1_080
SEED_BASE = 408_000_000

PYTHON_VERSION = "3.12.11"
PILLOW_VERSION = "11.3.0"
IMAGEIO_FFMPEG_VERSION = "0.6.0"
FFMPEG_VERSION = "7.0.2-static"
FFMPEG_LINUX_AMD64_SHA256 = (
    "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
)
BASE_IMAGE = (
    "python:3.12.11-slim-bookworm@"
    "sha256:c00fc7b44d844b6da22861ec24af43968a5200eac4ec607b4725d585165d6b49"
)
ENCODER_QP = 18
ENCODER_SPEC = (
    "imageio-ffmpeg/0.6.0;libx264;rgb24-to-yuv420p;qp=18;preset=medium;"
    "tune=animation;threads=1;gop=1;bframes=0;bitexact;metadata=none;faststart;"
    f"platform=linux-x86_64;ffmpeg_sha256={FFMPEG_LINUX_AMD64_SHA256}"
)

PROMPT = (
    "The object is released above the liquid. Predict what happens when it enters: "
    "using the material and liquid densities shown in the legend, make it float at "
    "the correct waterline with the submerged fraction equal to the density ratio, "
    "hover if the densities match, or sink to the bottom, with the liquid level "
    "rising by the displaced volume and ripples settling. Keep everything else in "
    "the scene unchanged."
)

WIDTH = 384
HEIGHT = 256
FPS = 12
INPUT_NUM_FRAMES = 36
TARGET_NUM_FRAMES = 48
FINAL_STATIC_FRAMES = 8
DYNAMIC_TARGET_FRAMES = TARGET_NUM_FRAMES - FINAL_STATIC_FRAMES
CLAMP_OPEN_START_FRAME = 6
RELEASE_FRAME = 10
PRECONTACT_GAP_PX = 2.0

TANK_OUTER_LEFT = 14
TANK_OUTER_RIGHT = 274
TANK_INNER_LEFT = 20.0
TANK_INNER_RIGHT = 268.0
TANK_INNER_WIDTH = TANK_INNER_RIGHT - TANK_INNER_LEFT
TANK_TOP = 30.0
TANK_BOTTOM = 238.0
INITIAL_SURFACE_Y = 130.0
LEGEND_LEFT = 280
LEGEND_TOP = 10

# Every model-visible text element is intentionally larger than the v0.1.0
# renderer. Keep these values explicit so layout/readability is testable rather
# than hidden in individual draw calls.
TITLE_FONT_SIZE = 12
BADGE_FONT_SIZE = 12
LEGEND_HEADER_FONT_SIZE = 12
LEGEND_LABEL_FONT_SIZE = 12
LEGEND_VALUE_FONT_SIZE = 14
LEGEND_TEXTURE_FONT_SIZE = 11
LEGEND_HINT_FONT_SIZE = 12
MIN_VISIBLE_FONT_SIZE = 11
BADGE_RADIUS = 7

AREA_ROOT_ITERATIONS = 64
SURFACE_ROOT_ITERATIONS = 64
MAX_AREA_FRACTION_ERROR = 1e-9
MAX_VOLUME_RESIDUAL_PX2 = 1e-9
AMBIGUITY_LOW = 0.98
AMBIGUITY_HIGH = 1.02
MIN_DECODED_PSNR_DB = 30.0
MAX_DECODED_FINAL_TRANSITION_ABS = 0
MAX_DECODED_FINAL_TRANSITION_MEAN_ABS = 0.0

D3_INDICES = (0, 5000, 9999)
CODEC_REGRESSION_INDICES = (12, 19, 20, 134)
GATE_B_CANDIDATE_INDICES = (12, 19, 20, 134, 5041, 6018, 9023, 9965)

CANONICAL_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)
LOCAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/local/Task_408_buoyancy_float_sink_prediction")
VALIDATION_S3_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_408_buoyancy_float_sink_prediction/runs"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_408_buoyancy_float_sink_prediction/"
)


@dataclass(frozen=True)
class LiquidSpec:
    key: str
    label: str
    density: int
    color: tuple[int, int, int]


@dataclass(frozen=True)
class MaterialSpec:
    key: str
    label: str
    density: int
    color: tuple[int, int, int]
    line_color: tuple[int, int, int]
    texture: str


LIQUIDS = (
    LiquidSpec("oil", "OIL", 850, (218, 174, 70)),
    LiquidSpec("water", "WATER", 1000, (68, 159, 218)),
    LiquidSpec("saltwater", "SALT", 1200, (65, 184, 177)),
)

MATERIALS = {
    "foam": MaterialSpec(
        "foam", "FOAM", 250, (241, 236, 202), (158, 151, 119), "bubbles"
    ),
    "wood": MaterialSpec("wood", "WOOD", 650, (173, 111, 59), (104, 58, 32), "grain"),
    "wax": MaterialSpec("wax", "WAX", 850, (230, 173, 73), (145, 91, 41), "droplets"),
    "ice": MaterialSpec("ice", "ICE", 920, (181, 226, 244), (93, 166, 198), "facets"),
    "gel": MaterialSpec("gel", "GEL", 1000, (131, 199, 134), (53, 121, 77), "waves"),
    "plastic": MaterialSpec(
        "plastic", "PLASTIC", 1050, (219, 105, 161), (132, 48, 100), "crosshatch"
    ),
    "composite": MaterialSpec(
        "composite", "COMP", 1200, (150, 126, 205), (85, 63, 142), "checker"
    ),
    "rubber": MaterialSpec(
        "rubber", "RUBBER", 1300, (69, 72, 82), (181, 186, 198), "dots"
    ),
    "stone": MaterialSpec(
        "stone", "STONE", 2400, (133, 130, 124), (76, 73, 69), "speckles"
    ),
    "metal": MaterialSpec(
        "metal", "METAL", 7800, (181, 189, 199), (83, 91, 104), "bands"
    ),
}

HOVER_MATERIAL_BY_LIQUID = {
    "oil": "wax",
    "water": "gel",
    "saltwater": "composite",
}

OUTCOMES = ("float", "hover", "sink")
DIFFICULTIES = ("single_far", "single_medium", "single_near", "dual_contrast")
SHAPES = ("rectangle", "circle", "triangle")
STRATIFICATION_PERIOD = len(OUTCOMES) * len(DIFFICULTIES) * len(SHAPES) * len(LIQUIDS)
EXTENSION_CELL_MULTIPLIER = 5
EXTENSION_CELL_OFFSET = 4

EXPECTED_PRIMARY_COUNTS = {"float": 3_333, "hover": 3_334, "sink": 3_333}
EXPECTED_DIFFICULTY_COUNTS = {
    "single_far": 2_500,
    "single_medium": 2_500,
    "single_near": 2_500,
    "dual_contrast": 2_500,
}
EXPECTED_SHAPE_COUNTS = {"rectangle": 3_333, "circle": 3_334, "triangle": 3_333}
EXPECTED_LIQUID_COUNTS = {"oil": 3_333, "water": 3_334, "saltwater": 3_333}
EXPECTED_OBJECT_OUTCOME_COUNTS = {"float": 4_166, "hover": 4_168, "sink": 4_166}
EXPECTED_CELL_FREQUENCIES = {92: 44, 93: 64}

COLORS = {
    "background": (239, 242, 247),
    "panel": (250, 251, 253),
    "panel_border": (104, 113, 128),
    "tank_glass": (218, 231, 239),
    "tank_edge": (57, 74, 91),
    "tank_highlight": (177, 204, 219),
    "surface": (235, 250, 255),
    "rail": (63, 69, 81),
    "clamp": (117, 127, 143),
    "clamp_dark": (57, 64, 77),
    "text": (29, 35, 44),
    "muted_text": (83, 91, 103),
    "match": (32, 135, 83),
}


@dataclass(frozen=True)
class CandidateStratum:
    primary_outcome: str
    difficulty: str
    shape: str
    liquid: LiquidSpec


def candidate_seed(candidate_index: int) -> int:
    if not 0 <= candidate_index < EXPECTED_FULL_SAMPLES:
        raise ValueError(f"candidate index must be in 0..{EXPECTED_FULL_SAMPLES - 1}")
    return SEED_BASE + candidate_index


def candidate_id(candidate_index: int) -> str:
    return f"analytic-seed-{candidate_seed(candidate_index):012d}"


def sample_id(candidate_index: int) -> str:
    candidate_seed(candidate_index)
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"


def stratification_offset(candidate_index: int) -> int:
    """Map a candidate to one of the 108 factorial cells.

    v0.2.0 preserves every v0.1.0 cell assignment in indices 0..1079. The
    extension then traverses a coprime affine permutation of the same cells.
    Complete 108-sample extension cycles remain factorially exact, while the
    final 64 cells give the 10,000-sample population maximally balanced
    outcome/shape/liquid marginals and exactly balanced difficulty marginals.
    """

    candidate_seed(candidate_index)
    if candidate_index < LEGACY_POPULATION_SAMPLES:
        return candidate_index % STRATIFICATION_PERIOD
    extension_index = candidate_index - LEGACY_POPULATION_SAMPLES
    return (
        EXTENSION_CELL_MULTIPLIER * (extension_index % STRATIFICATION_PERIOD)
        + EXTENSION_CELL_OFFSET
    ) % STRATIFICATION_PERIOD


def candidate_stratum(candidate_index: int) -> CandidateStratum:
    offset = stratification_offset(candidate_index)
    outcome_index = offset % len(OUTCOMES)
    difficulty_index = (offset // len(OUTCOMES)) % len(DIFFICULTIES)
    shape_index = (offset // (len(OUTCOMES) * len(DIFFICULTIES))) % len(SHAPES)
    liquid_index = offset // (len(OUTCOMES) * len(DIFFICULTIES) * len(SHAPES))
    return CandidateStratum(
        primary_outcome=OUTCOMES[outcome_index],
        difficulty=DIFFICULTIES[difficulty_index],
        shape=SHAPES[shape_index],
        liquid=LIQUIDS[liquid_index],
    )


def material_for(outcome: str, liquid: LiquidSpec, difficulty: str) -> MaterialSpec:
    if outcome == "hover":
        return MATERIALS[HOVER_MATERIAL_BY_LIQUID[liquid.key]]
    allowed = [
        material
        for material in MATERIALS.values()
        if (
            material.density < liquid.density
            if outcome == "float"
            else material.density > liquid.density
        )
        and not AMBIGUITY_LOW <= material.density / liquid.density <= AMBIGUITY_HIGH
    ]
    allowed.sort(key=lambda item: item.density)
    if not allowed:
        raise ValueError(f"no {outcome} material for {liquid.key}")
    if difficulty == "single_far":
        return allowed[0] if outcome == "float" else allowed[-1]
    if difficulty == "single_medium":
        return allowed[len(allowed) // 2]
    return allowed[-1] if outcome == "float" else allowed[0]
