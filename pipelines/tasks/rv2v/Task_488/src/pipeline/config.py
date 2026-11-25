"""Load the single versioned rendering and generation configuration."""

import json
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[2]


def load_config():
    c = json.loads((TASK_ROOT / "config/task-config.json").read_text())
    r = c["rendering"]
    if c["schema_version"] != "task488-config/1":
        raise ValueError("unsupported configuration schema")
    if c["source"]["grid"] != [495, 436, 8] or c["source"]["direction_order"] != [
        "NE",
        "SE",
        "SW",
        "NW",
    ]:
        raise ValueError("unsupported source channel layout")
    if (r["width"], r["height"], r["map_height"], r["legend_height"]) != (
        1744,
        1980,
        1980,
        132,
    ):
        raise ValueError("unsupported direction/legend geometry")
    if (
        r["quadrants"] != [["NW", "NE"], ["SW", "SE"]]
        or r["source_cell_size"] != 4
        or r["direction_block_size"] != 2
    ):
        raise ValueError("unsupported chroma-aligned quadrants")
    if r["brightness"] != "0 if volume==0 else 64+isqrt(volume*191*191//255)" or r[
        "speed_bins"
    ] != list(range(0, 257, 32)):
        raise ValueError("unsupported lookup version")
    if (
        r["rgb_quantization"] != "(palette*brightness+127)//255"
        or r["per_window_normalization"]
    ):
        raise ValueError("unsupported RGB quantization")
    if len(r["palette"]) != 8 or any(
        len(x) != 3 or min(x) < 0 or max(x) > 255 for x in r["palette"]
    ):
        raise ValueError("invalid palette")
    expected_media = {
        "fps": 1,
        "frames_each": 12,
        "codec": "libx264",
        "crf": 12,
        "preset": "medium",
        "pixel_format": "yuv420p",
        "sws_flags": "neighbor+bitexact",
        "threads": 1,
        "keyint": 12,
        "bframes": 0,
    }
    if c["media"] != expected_media:
        raise ValueError(
            "unsupported codec profile; change renderer/version and revalidate"
        )
    if c["source"].get("release_channel_indices") != {
        "2020": list(range(8)),
        "2021": list(range(8)),
        "2022": [0, 1, 4, 5, 6, 7, 2, 3],
    }:
        raise ValueError("source adapter configuration differs from verified releases")
    if (
        c["windows"]["input"] != 12
        or c["windows"]["target"] != 12
        or c["windows"]["stride"] not in (1, 12)
    ):
        raise ValueError("unsupported temporal window configuration")
    if c["review"]["gate_b_count"] != 8 or c["review"]["gate_c_count"] != 8:
        raise ValueError("Owner review cohort must contain exactly eight samples")
    if c["full_population_frozen"] and (
        len(c["review"]["ordinals"]) != 8
        or len(set(c["review"]["ordinals"])) != 8
        or not c["review"]["evaluator_login"]
    ):
        raise ValueError("frozen census lacks the selected reviewer/cohort")
    return c
