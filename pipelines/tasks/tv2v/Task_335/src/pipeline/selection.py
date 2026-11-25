from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

from .config import PILOT_SAMPLES_PER_STRATUM, STRATUM_ORDER


SCENE_NAME = re.compile(r"^scene_(?P<number>[0-9]+)_(?P<motion>FM|LM)(?P<shake>_Shake)?$")


def parse_scene_name(scene_name: str) -> tuple[int, str]:
    match = SCENE_NAME.fullmatch(scene_name)
    if match is None:
        raise ValueError(f"non-canonical S2R-HDR scene name: {scene_name}")
    number = int(match.group("number"))
    motion = match.group("motion")
    shake = "shake" if match.group("shake") else "no-shake"
    return number, f"{motion}/{shake}"


def deterministic_pilot_selection(
    scene_names: Iterable[str],
    *,
    samples_per_stratum: int = PILOT_SAMPLES_PER_STRATUM,
) -> list[str]:
    if samples_per_stratum <= 0:
        raise ValueError("samples_per_stratum must be positive")
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    seen: set[str] = set()
    for scene_name in scene_names:
        if scene_name in seen:
            raise ValueError(f"duplicate scene name: {scene_name}")
        seen.add(scene_name)
        number, stratum = parse_scene_name(scene_name)
        grouped[stratum].append((number, scene_name))
    missing = [
        stratum
        for stratum in STRATUM_ORDER
        if len(grouped[stratum]) < samples_per_stratum
    ]
    if missing:
        raise ValueError("insufficient scenes for strata: " + ", ".join(missing))
    selected: list[str] = []
    for stratum in STRATUM_ORDER:
        ordered = sorted(grouped[stratum], key=lambda item: (item[0], item[1]))
        selected.extend(scene_name for _, scene_name in ordered[:samples_per_stratum])
    return selected
