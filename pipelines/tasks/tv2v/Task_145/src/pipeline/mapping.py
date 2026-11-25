"""Exact object-to-box-color mapping for Task_145 prompts and metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import PROMPT_INSTRUCTION
from .render import instance_color_rgb


def object_box_color_mapping(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify every official annotation object and assign its rendered RGB color."""
    mapping = []
    seen_uids: set[str] = set()
    for annotation_index, obj in enumerate(objects):
        label = obj.get("label")
        uid = obj.get("uid")
        object_id = obj.get("objectId")
        aligned = obj.get("segments", {}).get("obbAligned", {})
        centroid = aligned.get("centroid")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"annotation {annotation_index} has no object label")
        if not isinstance(uid, str) or not uid.strip() or uid in seen_uids:
            raise ValueError(f"annotation {annotation_index} has an invalid or duplicate uid")
        if not isinstance(object_id, int):
            raise ValueError(f"annotation {annotation_index} has an invalid objectId")
        if (
            not isinstance(centroid, list)
            or len(centroid) != 3
            or not all(isinstance(value, (int, float)) for value in centroid)
        ):
            raise ValueError(f"annotation {annotation_index} has an invalid aligned centroid")
        seen_uids.add(uid)
        rgb = instance_color_rgb(annotation_index)
        mapping.append(
            {
                "annotation_index": annotation_index,
                "object_id": object_id,
                "uid": uid,
                "label": label.strip(),
                "centroid_xyz_m": [round(float(value), 6) for value in centroid],
                "box_color_rgb": list(rgb),
                "box_color_hex": "#" + "".join(f"{value:02X}" for value in rgb),
            }
        )
    return mapping


def mapped_prompt(mapping: list[dict[str, Any]]) -> str:
    """Build the complete per-sample prompt that deterministically defines box colors."""
    lines = [
        PROMPT_INSTRUCTION,
        "Use this exact official-annotation object-to-rendered-box-color mapping:",
    ]
    for item in mapping:
        centroid = ", ".join(f"{value:.6f}" for value in item["centroid_xyz_m"])
        rgb = ", ".join(str(value) for value in item["box_color_rgb"])
        lines.append(
            f'- annotation[{item["annotation_index"]}] label="{item["label"]}" '
            f'objectId={item["object_id"]} uid="{item["uid"]}" '
            f"centroid_xyz_m=[{centroid}] -> RGB({rgb}) {item['box_color_hex']}."
        )
    return "\n".join(lines)


def validate_mapped_prompt(prompt: str, mapping: list[dict[str, Any]]) -> None:
    if prompt != mapped_prompt(mapping):
        raise ValueError("prompt does not exactly match object_box_color_mapping")


def validate_sample_mapping(directory: Path) -> None:
    metadata = json.loads((directory / "metadata.json").read_text())
    mapping = metadata.get("optional", {}).get("object_box_color_mapping")
    if not isinstance(mapping, list) or not mapping:
        raise ValueError("metadata.optional.object_box_color_mapping must be a non-empty list")
    validate_mapped_prompt((directory / "prompt.txt").read_text().rstrip("\n"), mapping)
