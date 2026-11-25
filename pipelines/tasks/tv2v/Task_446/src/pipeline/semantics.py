"""Deterministic Task 446 admission policy.

The source family mixes weather/time-of-day edits with season/environment edits.
Task 446 accepts only rows whose complete publisher instruction list agrees that
the primary requested effect is seasonal palette or seasonal environment.
"""

from __future__ import annotations

import re

SEASON = re.compile(r"\b(spring|summer|autumn|fall|winter|season|seasonal)\b", re.I)
PURE_SEASON_OPENING = re.compile(
    r"^(?:a |an )?(?:fresh |soft |cold |bright |dreamy |late |early |crisp )*"
    r"(spring|summer|autumn|fall|winter)\b",
    re.I,
)
PALETTE = re.compile(
    r"\b(?:spring (?:green|pink)|late spring lavender|summer (?:golden|blue)|"
    r"autumn (?:red|orange|earthy yellow)|early autumn yellow|winter (?:blue|white)) tone\b",
    re.I,
)
PREFIX = re.compile(
    r"^(?:(?:change|turn|transform|make|keep|maintain)\s+(?:the\s+)?)?"
    r"(?:weather|lighting|time(?:\s+of\s+day)?)\s*"
    r"(?:(?:into|to|as|at|with)\s*)?:?\s*",
    re.I,
)

WEATHER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rain", re.compile(r"\b(rain|rainy|raindrops?|drizzle|showers?|downpour)\b", re.I)),
    ("snow", re.compile(r"\b(snow|snowy|snowfall|snowflakes?|flakes?|flurr(?:y|ies)|blizzard|frost)\b", re.I)),
    ("fog_haze", re.compile(r"\b(fog|foggy|mist|misty|haze|hazy)\b", re.I)),
    ("wind", re.compile(r"\b(wind|windy|breeze|breezy|gusts?)\b", re.I)),
    ("storm", re.compile(r"\b(storm|stormy|thunder|lightning)\b", re.I)),
    ("night", re.compile(r"\b(night|nighttime|moon|moonlight|moonlit|starlight|star-filled)\b", re.I)),
    ("day_transition", re.compile(r"\b(daylight|daytime|dawn|dusk|sunrise|sunset|twilight|golden hour|late afternoon)\b", re.I)),
    ("sky_light", re.compile(r"\b(clouds?|cloudy|overcast|sunny|sunlight|sun glare|clear sky)\b", re.I)),
    ("heat_atmosphere", re.compile(r"\b(heat waves?|hot air|humid(?:ity)?)\b", re.I)),
)


def primary_effect(instruction: str) -> str:
    text = " ".join(instruction.strip().split())
    return PREFIX.sub("", text, count=1).strip(" :-–—")


def classify_instruction(instruction: object) -> tuple[bool, str, tuple[str, ...]]:
    if not isinstance(instruction, str) or not instruction.strip():
        return False, "invalid_instruction", ()
    text = " ".join(instruction.strip().split())
    if text.lower().startswith("vfx editing:"):
        return False, "adjacent_vfx_family", ()
    primary = primary_effect(text)
    weather_tags = tuple(name for name, pattern in WEATHER_PATTERNS if pattern.search(text))
    if PALETTE.search(primary) or PURE_SEASON_OPENING.search(primary):
        return True, "eligible_season_environment", weather_tags
    if SEASON.search(primary) and not weather_tags:
        return True, "eligible_season_environment", ()
    return False, "outside_season_environment", weather_tags


def classify_instruction_list(instructions: object) -> tuple[bool, str, tuple[str, ...]]:
    if not isinstance(instructions, list) or not instructions:
        return False, "missing_instructions", ()
    decisions = [classify_instruction(item) for item in instructions]
    statuses = {(eligible, reason) for eligible, reason, _ in decisions}
    if len(statuses) != 1:
        return False, "instruction_semantics_disagree", ()
    eligible, reason = next(iter(statuses))
    tags = tuple(sorted({tag for _, _, row_tags in decisions for tag in row_tags}))
    return eligible, reason, tags
