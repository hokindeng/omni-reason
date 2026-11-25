#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import GeoNamesSource, NaturalEarthTexture  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CITIES_RAW_URI,
    CITIES_SHA256,
    EXPECTED_RAW_ROWS,
    TEXTURE_RAW_URI,
    TEXTURE_SHA256,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify and census Task 654 Raw sources"
    )
    parser.add_argument("--cities-archive", type=Path, required=True)
    parser.add_argument("--texture-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = GeoNamesSource(args.cities_archive.resolve(), verify_source=True)
    texture = NaturalEarthTexture(args.texture_archive.resolve(), verify_source=True)
    candidates = source.inventory()
    image = texture.load()
    report = {
        "schema": "task654-source-inspection/1",
        "cities": {
            "uri": CITIES_RAW_URI,
            "sha256": CITIES_SHA256,
            "raw_row_count": EXPECTED_RAW_ROWS,
            "candidate_count": len(candidates),
            "retained_unique_geoname_ids": len(
                {item.geoname_id for item in candidates}
            ),
            "unique_coordinate_pairs": len(
                {(item.latitude, item.longitude) for item in candidates}
            ),
        },
        "texture": {
            "uri": TEXTURE_RAW_URI,
            "sha256": TEXTURE_SHA256,
            "mode": image.mode,
            "size": list(image.size),
        },
    }
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists() and args.output.read_text(encoding="utf-8") != payload:
            raise FileExistsError(
                f"Refusing to overwrite different report: {args.output}"
            )
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
