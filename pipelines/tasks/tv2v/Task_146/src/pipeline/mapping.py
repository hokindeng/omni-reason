"""Exact action-to-color mapping for Task_146 prompts, metadata, and rendering."""

from __future__ import annotations

import colorsys
import json
from pathlib import Path
from typing import Any

from .config import PALETTE_RGB, PROMPT_INSTRUCTION


def action_color_rgb(label_id: int) -> tuple[int, int, int]:
    """Return one stable high-contrast RGB color for an official action class."""
    if label_id < 0:
        raise ValueError("label_id must be non-negative")
    if label_id < len(PALETTE_RGB):
        return PALETTE_RGB[label_id]
    hue = ((label_id - len(PALETTE_RGB) + 1) * 0.6180339887498949) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.82, 0.96)
    return round(red * 255), round(green * 255), round(blue * 255)


def action_color_mapping(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map every unique official label in a sample to its stable rendered color."""
    labels: dict[int, str] = {}
    for segment in segments:
        label_id = int(segment["label_id"])
        label = str(segment["label"]).strip()
        if label_id < 0 or not label:
            raise ValueError("invalid action label")
        if label_id in labels and labels[label_id] != label:
            raise ValueError(f"inconsistent label text for label_id {label_id}")
        labels[label_id] = label
    if not labels:
        raise ValueError("sample has no action labels")
    mapping = []
    for label_id, label in sorted(labels.items()):
        rgb = action_color_rgb(label_id)
        mapping.append(
            {
                "label_id": label_id,
                "label": label,
                "active_color_rgb": list(rgb),
                "active_color_hex": "#" + "".join(f"{value:02X}" for value in rgb),
            }
        )
    colors = [tuple(item["active_color_rgb"]) for item in mapping]
    if len(colors) != len(set(colors)):
        raise ValueError("action color mapping contains a collision")
    return mapping


def mapped_prompt(mapping: list[dict[str, Any]]) -> str:
    """Build the complete per-sample prompt from the exact rendered mapping."""
    lines = [PROMPT_INSTRUCTION, "Action-to-active-color mapping:"]
    for item in mapping:
        rgb = ", ".join(str(value) for value in item["active_color_rgb"])
        label = json.dumps(item["label"], ensure_ascii=False)
        lines.append(f"- {label} -> RGB({rgb}) {item['active_color_hex']}.")
    return "\n".join(lines)


def validate_mapped_prompt(prompt: str, mapping: list[dict[str, Any]]) -> None:
    if prompt != mapped_prompt(mapping):
        raise ValueError("prompt does not exactly match action_color_mapping")


def validate_sample_mapping(directory: Path) -> None:
    metadata = json.loads((directory / "metadata.json").read_text())
    mapping = metadata.get("optional", {}).get("action_color_mapping")
    if not isinstance(mapping, list) or not mapping:
        raise ValueError("metadata.optional.action_color_mapping must be a non-empty list")
    validate_mapped_prompt((directory / "prompt.txt").read_text().rstrip("\n"), mapping)
    by_id = {item["label_id"]: item for item in mapping}
    expected = action_color_mapping(metadata["optional"]["action_intervals"])
    if mapping != expected:
        raise ValueError("action_color_mapping is not the canonical label mapping")
    for interval in metadata["optional"]["action_intervals"]:
        if interval["label_id"] not in by_id:
            raise ValueError("action interval has no prompt color mapping")
