#!/usr/bin/env python3
"""Decode and classify every BS-RSC input frame for restricted internal use."""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

FRAME = re.compile(r"^(\d{5})\.png$")
SPLITS = {"train", "val", "test"}


def scene_key(name: str) -> tuple[str, str] | None:
    parts = PurePosixPath(name).parts
    for index, part in enumerate(parts):
        if part in SPLITS and len(parts) > index + 3:
            split, scene, role = parts[index : index + 3]
            if scene.startswith("Scene") and role == "RS" and FRAME.match(parts[index + 3]):
                return split, scene
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    profile = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_profileface.xml"
    )
    plate = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
    )
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("BS-RSC ZIP contains duplicate member names")
        for name in sorted(names):
            key = scene_key(name)
            if key is not None:
                grouped[key].append(name)
        rows = []
        for (split, scene), members in sorted(
            grouped.items(), key=lambda item: ({"train": 0, "val": 1, "test": 2}[item[0][0]], int(item[0][1][5:]))
        ):
            face_frames = profile_frames = plate_frames = 0
            for name in members:
                payload = np.frombuffer(archive.read(name), dtype=np.uint8)
                image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (768, 1024):
                    raise ValueError(f"Could not decode native 1024x768 frame: {name}")
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (512, 384), interpolation=cv2.INTER_AREA)
                if len(face.detectMultiScale(gray, 1.12, 5, minSize=(18, 18))):
                    face_frames += 1
                if (
                    len(profile.detectMultiScale(gray, 1.12, 5, minSize=(18, 18)))
                    or len(
                        profile.detectMultiScale(
                            cv2.flip(gray, 1), 1.12, 5, minSize=(18, 18)
                        )
                    )
                ):
                    profile_frames += 1
                if len(plate.detectMultiScale(gray, 1.12, 5, minSize=(18, 8))):
                    plate_frames += 1
            rows.append(
                {
                    "source_id": f"{split}/{scene}",
                    "frames_scanned": len(members),
                    "frontal_face_detector_frames": face_frames,
                    "profile_face_detector_frames": profile_frames,
                    "license_plate_detector_frames": plate_frames,
                    "disposition": "restricted_internal_only",
                    "reason_code": "BSRSC_REAL_STREET_INTERNAL",
                    "public_hosting": False,
                    "final_eligible_after_gate_b": True,
                }
            )

    expected = {"train": 50, "val": 16, "test": 15}
    observed = {
        split: sum(row["source_id"].startswith(f"{split}/") for row in rows)
        for split in expected
    }
    if observed != expected or any(row["frames_scanned"] != 50 for row in rows):
        raise ValueError(f"Unexpected BS-RSC audit scope: {observed}")
    result = {
        "schema": "task119-bsrsc-privacy-disposition/1.0",
        "archive": {
            "name": args.archive.name,
            "expected_sha256": "540d0698f85ca4524e02c05cf34ca62dd651d90c28741a391677ef817f0adccf",
        },
        "scope": {
            "scenes": len(rows),
            "rs_frames_scanned": sum(row["frames_scanned"] for row in rows),
            "split_counts": observed,
        },
        "policy": {
            "classification": "restricted_internal_only",
            "public_redistribution": False,
            "public_review_media": False,
            "commercial_use_clearance": False,
            "detector_limit": (
                "Haar detections are conservative triage signals, not proof that a frame "
                "contains or does not contain identifiable information."
            ),
        },
        "scenes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["scope"], indent=2))


if __name__ == "__main__":
    main()
