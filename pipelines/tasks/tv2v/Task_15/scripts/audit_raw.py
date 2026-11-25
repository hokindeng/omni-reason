#!/usr/bin/env python3
"""Full fail-closed audit of the retained DAVIS Raw archive."""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config as defaults
from src.pipeline.pipeline import discover_candidates, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all Task 15 DAVIS Raw pairs")
    parser.add_argument("--raw-archive", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    archive_sha256 = sha256_file(args.raw_archive)
    payload_digests: dict[str, str] = {}
    duplicate_payloads: list[dict] = []
    decoded_pairs = 0
    foreground_pixels = 0
    with zipfile.ZipFile(args.raw_archive) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Raw archive contains duplicate member paths")
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Raw archive CRC failure: {bad_member}")
        candidates = discover_candidates(archive)
        for candidate in candidates:
            sequence_geometry: set[tuple[int, int]] = set()
            for rgb_member, mask_member in zip(
                candidate.rgb_members, candidate.mask_members
            ):
                rgb_bytes = archive.read(rgb_member)
                mask_bytes = archive.read(mask_member)
                with Image.open(io.BytesIO(rgb_bytes)) as image:
                    rgb = np.asarray(image.convert("RGB"))
                with Image.open(io.BytesIO(mask_bytes)) as image:
                    mask = np.asarray(image)
                if mask.ndim == 3:
                    mask = np.any(mask != 0, axis=2)
                else:
                    mask = mask != 0
                if rgb.shape[:2] != mask.shape:
                    raise ValueError(f"{rgb_member}: RGB/mask geometry mismatch")
                sequence_geometry.add((rgb.shape[1], rgb.shape[0]))
                foreground_pixels += int(mask.sum())
                decoded_pairs += 1
                for member, payload in (
                    (rgb_member, rgb_bytes),
                    (mask_member, mask_bytes),
                ):
                    digest = hashlib.sha256(payload).hexdigest()
                    previous = payload_digests.get(digest)
                    if previous is not None:
                        duplicate_payloads.append(
                            {"sha256": digest, "first": previous, "duplicate": member}
                        )
                    else:
                        payload_digests[digest] = member
            if sequence_geometry != {(candidate.width, candidate.height)}:
                raise ValueError(
                    f"{candidate.sequence}: inconsistent frame geometry "
                    f"{sorted(sequence_geometry)}"
                )
    exclusions = [
        {
            "ordinal": candidate.ordinal,
            "sample_id": candidate.sample_id,
            "split": candidate.split,
            "sequence": candidate.sequence,
            "width": candidate.width,
            "height": candidate.height,
            "reason": candidate.packaging_exclusion,
        }
        for candidate in candidates
        if candidate.packaging_exclusion
    ]
    observed_exclusions = {
        item["sequence"]: (item["width"], item["height"]) for item in exclusions
    }
    if observed_exclusions != defaults.EXPECTED_YUV420P_EXCLUSIONS:
        raise ValueError(
            "H.264/yuv420p exclusions differ from the frozen source audit: "
            f"{observed_exclusions}"
        )
    report = {
        "schema_version": "task15-raw-audit/1",
        "archive": str(args.raw_archive),
        "archive_bytes": args.raw_archive.stat().st_size,
        "archive_sha256": archive_sha256,
        "candidate_count": len(candidates),
        "train_count": sum(item.split == "train" for item in candidates),
        "val_count": sum(item.split == "val" for item in candidates),
        "packaging_eligible_count": len(candidates) - len(exclusions),
        "packaging_exclusion_count": len(exclusions),
        "packaging_exclusions": exclusions,
        "decoded_rgb_mask_pairs": decoded_pairs,
        "foreground_pixels": foreground_pixels,
        "duplicate_payload_count": len(duplicate_payloads),
        "duplicate_payloads": duplicate_payloads,
        "status": "PASS",
    }
    if decoded_pairs != 6208:
        raise ValueError(f"Expected 6208 RGB/mask pairs, decoded {decoded_pairs}")
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
