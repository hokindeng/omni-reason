from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from .config import (
    LABEL_DICTIONARY_SHA256,
    PROMPT_CLOSING,
    PROMPT_PREAMBLE,
)
from .palette import RENDER_PALETTE


def load_official_category_names(path: Path) -> dict[int, str]:
    payload = path.read_bytes()
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != LABEL_DICTIONARY_SHA256:
        raise ValueError(
            "Official VSPW category dictionary hash mismatch: "
            f"{observed_sha256} != {LABEL_DICTIONARY_SHA256}"
        )
    raw = json.loads(payload)
    if not isinstance(raw, dict):
        raise ValueError("Official VSPW category dictionary must be an object")
    category_names: dict[int, str] = {}
    for name, raw_label in raw.items():
        if (
            not isinstance(name, str)
            or not name
            or "|" in name
            or "," in name
            or "\n" in name
            or "\r" in name
            or not isinstance(raw_label, str)
            or not raw_label.isdigit()
        ):
            raise ValueError("Malformed official VSPW category dictionary entry")
        label = int(raw_label)
        if label in category_names:
            raise ValueError(f"Duplicate official VSPW label value: {label}")
        category_names[label] = name
    if set(category_names) != set(range(125)):
        raise ValueError("Official VSPW category dictionary must cover labels 0 through 124")
    return category_names


def build_sample_prompt(
    label_values: tuple[int, ...],
    category_names: Mapping[int, str],
) -> str:
    if label_values != tuple(sorted(set(label_values))):
        raise ValueError("Prompt label values must be unique and ascending")
    if not label_values:
        raise ValueError("Prompt label values must not be empty")
    invalid = [label for label in label_values if label not in range(125) and label != 255]
    if invalid:
        raise ValueError(f"Prompt contains undocumented VSPW labels: {invalid}")
    missing = [label for label in label_values if label != 255 and label not in category_names]
    if missing:
        raise ValueError(f"Prompt category names are missing for VSPW labels: {missing}")
    legend = []
    for label in label_values:
        category = "unlabeled" if label == 255 else category_names[label]
        red, green, blue = (int(channel) for channel in RENDER_PALETTE[label])
        legend.append(f"{category} | RGB({red}, {green}, {blue})")
    return "\n".join(
        (
            PROMPT_PREAMBLE,
            *legend,
            PROMPT_CLOSING,
        )
    )


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
