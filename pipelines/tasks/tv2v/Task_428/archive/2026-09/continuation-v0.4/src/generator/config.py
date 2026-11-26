"""Frozen Task_428 identity, candidate census, renderer domains, and media contract."""

from __future__ import annotations

from dataclasses import dataclass


TASK_ID = "Task_428"
TASK_NAME = "action_conditioned_environment_transformation_rollout"
PIPELINE_NAME = "task428-procgen-render-domain-rollout"
PIPELINE_VERSION = "0.4.0"
PROCGEN_REPOSITORY = "https://github.com/openai/procgen.git"
PROCGEN_COMMIT = "37b521dbb530f0734fd82f72d921f5e0e715c0d1"
PROCGEN_NATIVE_RENDER_MODE = "rgb_array"
PROCGEN_NATIVE_RENDER_RESOLUTION = 512
WIDTH = PROCGEN_NATIVE_RENDER_RESOLUTION
HEIGHT = PROCGEN_NATIVE_RENDER_RESOLUTION
FPS = 15
INPUT_FRAMES = 24
FUTURE_STEPS = 81
TARGET_FRAMES = 81
HISTORY_ACTIONS = INPUT_FRAMES - 1
SAMPLES_PER_GAME_PAIR = 100

# Task-specific exposure/readability screen. Values are normalized Rec.709 luma
# measured on the exact native 512x512 frames before encoding. These deliberately
# allow legitimate dark/space Procgen scenes while rejecting black, nearly black,
# or effectively flat media that cannot support complete human review.
MIN_FRAME_MEAN_LUMA = 0.12
MIN_FRAME_P95_LUMA = 0.20
MIN_DECODED_FRAME_P95_LUMA = 0.19
MIN_FRAME_P95_P05_CONTRAST = 0.02

GAMES = (
    "bigfish", "bossfight", "caveflyer", "chaser", "climber", "coinrun",
    "dodgeball", "fruitbot", "heist", "jumper", "leaper", "maze", "miner",
    "ninja", "plunder", "starpilot",
)
DOMAINS = ("Verdant", "Arid", "Frozen", "Rocky-Industrial")
DOMAIN_PAIRS = tuple((source, target) for source in DOMAINS for target in DOMAINS if source != target)
EXPECTED_FULL_SAMPLES = len(GAMES) * len(DOMAIN_PAIRS) * SAMPLES_PER_GAME_PAIR

ACTION_NAMES = (
    "LEFT+DOWN", "LEFT", "LEFT+UP", "DOWN", "NOOP", "UP", "RIGHT+DOWN",
    "RIGHT", "RIGHT+UP", "D", "A", "W", "S", "Q", "E",
)

DOMAIN_MATERIALS = {
    "Verdant": "leafy green surfaces with moss, vines, and visible organic patterns",
    "Arid": "sun-baked sand and ochre clay with visible cracked-earth patterns",
    "Frozen": "bright snow and blue-white ice with visible crystalline facets",
    "Rocky-Industrial": "dark stone and steel panels with visible seams, rivets, and brass details",
}

DOMAIN_SCENES = {
    "Verdant": "a lush green world covered with plant-like textures",
    "Arid": "a dry desert world built from sand and cracked clay",
    "Frozen": "a frozen world built from snow and faceted ice",
    "Rocky-Industrial": "a rugged industrial world built from dark stone and metal panels",
}


@dataclass(frozen=True)
class Candidate:
    index: int
    game_index: int
    pair_index: int
    slot: int
    game: str
    source_domain: str
    target_domain: str
    candidate_id: str
    level_seed_base: int
    action_seed_base: int


def candidate_for_index(index: int) -> Candidate:
    if not 0 <= index < EXPECTED_FULL_SAMPLES:
        raise ValueError(f"candidate index must be in 0..{EXPECTED_FULL_SAMPLES - 1}")
    per_game = len(DOMAIN_PAIRS) * SAMPLES_PER_GAME_PAIR
    game_index, within_game = divmod(index, per_game)
    pair_index, slot = divmod(within_game, SAMPLES_PER_GAME_PAIR)
    game = GAMES[game_index]
    source_domain, target_domain = DOMAIN_PAIRS[pair_index]
    candidate_id = (
        f"procgen-{game}-{source_domain.lower()}-to-{target_domain.lower()}-slot-{slot:03d}"
    )
    return Candidate(
        index=index,
        game_index=game_index,
        pair_index=pair_index,
        slot=slot,
        game=game,
        source_domain=source_domain,
        target_domain=target_domain,
        candidate_id=candidate_id,
        level_seed_base=428_000_000 + game_index * 100_000 + pair_index * 1_000 + slot,
        action_seed_base=1_428_000_000 + game_index * 100_000 + pair_index * 1_000 + slot,
    )


def sample_id(index: int) -> str:
    candidate_for_index(index)
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"


def validation_candidate_indices() -> tuple[int, ...]:
    result = []
    for game_index in range(len(GAMES)):
        pair_index = game_index % len(DOMAIN_PAIRS)
        slot = (game_index * 7) % SAMPLES_PER_GAME_PAIR
        result.append((game_index * len(DOMAIN_PAIRS) + pair_index) * SAMPLES_PER_GAME_PAIR + slot)
    return tuple(result)


def validation_candidate_ids() -> tuple[str, ...]:
    return tuple(candidate_for_index(index).candidate_id for index in validation_candidate_indices())


def index_for_candidate_id(candidate_id: str) -> int:
    for game_index, game in enumerate(GAMES):
        if not candidate_id.startswith(f"procgen-{game}-"):
            continue
        for pair_index, (source, target) in enumerate(DOMAIN_PAIRS):
            prefix = f"procgen-{game}-{source.lower()}-to-{target.lower()}-slot-"
            if candidate_id.startswith(prefix):
                slot_text = candidate_id[len(prefix):]
                if len(slot_text) != 3 or not slot_text.isdigit():
                    break
                slot = int(slot_text)
                index = (game_index * len(DOMAIN_PAIRS) + pair_index) * SAMPLES_PER_GAME_PAIR + slot
                if candidate_for_index(index).candidate_id == candidate_id:
                    return index
    raise ValueError(f"unknown Task_428 candidate ID: {candidate_id}")
