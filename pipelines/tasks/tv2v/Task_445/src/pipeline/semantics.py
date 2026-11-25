"""Deterministic admission and semantic tags for RefVideo6M weather prompts."""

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

TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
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


def semantic_tags(instruction: str) -> tuple[str, ...]:
    return tuple(name for name, pattern in TAG_PATTERNS if pattern.search(instruction))


def classify_instruction(instruction: str) -> tuple[bool, str, tuple[str, ...]]:
    if not isinstance(instruction, str) or not instruction.strip():
        return False, "invalid_instruction", ()
    text = " ".join(instruction.strip().split())
    lowered = text.lower()
    if lowered.startswith("vfx editing:"):
        return False, "adjacent_vfx_family", ()
    primary = primary_effect(text)
    tags = semantic_tags(text)
    if PALETTE.search(primary) or PURE_SEASON_OPENING.search(primary):
        return False, "season_environment_primary", tags
    if SEASON.search(primary) and not tags:
        return False, "season_environment_primary", ()
    if not (
        "weather" in lowered
        or lowered.startswith("make it nighttime")
        or lowered.startswith("change the lighting")
        or lowered.startswith("change the time")
        or lowered.startswith("transform the lighting")
    ):
        return False, "outside_weather_family", tags
    if not tags:
        return False, "unsupported_or_nonvisual_weather_effect", ()
    return True, "eligible_weather", tags


def classify_instruction_list(instructions: object) -> tuple[bool, str, tuple[str, ...]]:
    if not isinstance(instructions, list) or not instructions:
        return False, "missing_instructions", ()
    decisions = [classify_instruction(item) for item in instructions]
    if any(not isinstance(item, str) or not item.strip() for item in instructions):
        return False, "invalid_instruction", ()
    statuses = {(eligible, reason) for eligible, reason, _ in decisions}
    if len(statuses) != 1:
        return False, "instruction_semantics_disagree", ()
    eligible, reason = next(iter(statuses))
    tags = tuple(sorted({tag for _, _, row_tags in decisions for tag in row_tags}))
    return eligible, reason, tags
