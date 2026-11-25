#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageDraw


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline import pipeline as task_pipeline  # noqa: E402

IMAGE_RE = re.compile(
    r"^GermPredDataset/PennisetumGlaucum/img/(pg\d+_\d+)_img(\d{3})\.jpg$"
)


def annotation_name(image_name: str) -> str:
    return image_name.replace("/img/", "/true_ann/").replace(".jpg", ".xml")


def parse_annotation(data: bytes) -> dict:
    root = ET.fromstring(data)
    width = int(root.findtext("size/width", "0"))
    height = int(root.findtext("size/height", "0"))
    objects = []
    for item in root.findall("object"):
        box = item.find("bndbox")
        assert box is not None
        coords = [
            int(float(box.findtext(key, "0")))
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        objects.append({"label": item.findtext("name"), "box": coords})
    return {"width": width, "height": height, "objects": objects}


def center(box: list[int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def area(box: list[int]) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def contains(box: list[int], point: tuple[float, float], margin: int = 8) -> bool:
    return (
        box[0] - margin <= point[0] <= box[2] + margin
        and box[1] - margin <= point[1] <= box[3] + margin
    )


def image_metrics(data: bytes) -> tuple[bytes, bytes, dict]:
    image = Image.open(BytesIO(data)).convert("RGB")
    image.load()
    resized = image.resize((512, 288), Image.Resampling.BOX)
    rgb = resized.tobytes()
    gray = resized.resize((128, 72), Image.Resampling.BOX).convert("L").tobytes()
    return rgb, gray, {
        "width": image.width,
        "height": image.height,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "decoded_pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        names_by_sequence: dict[str, dict[int, str]] = defaultdict(dict)
        for name in archive.namelist():
            match = IMAGE_RE.match(name)
            if match:
                names_by_sequence[match.group(1)][int(match.group(2))] = name

        rows = []
        strict_frame_evidence = {}
        failures = Counter()
        for sequence, members in sorted(names_by_sequence.items()):
            if sorted(members) != list(range(1, 98)):
                failures["frame_count"] += 1
                continue
            anns = {}
            image_cache = {}
            for ordinal in range(1, 98):
                name = members[ordinal]
                data = archive.read(name)
                rgb, gray, metrics = image_metrics(data)
                image_cache[ordinal] = (data, rgb, gray, metrics)
                anns[ordinal] = parse_annotation(archive.read(annotation_name(name)))
            if any(
                ann["width"] != 624
                or ann["height"] != 624
                or len(ann["objects"]) != 10
                for ann in anns.values()
            ):
                failures["annotation_shape"] += 1
                continue
            labels = {
                ordinal: [item["label"] for item in anns[ordinal]["objects"]]
                for ordinal in range(1, 98)
            }
            germinated = {
                ordinal: sum(label.endswith("_el") for label in labels[ordinal])
                for ordinal in range(1, 98)
            }
            input_first_ordinal = next(
                (
                    ordinal
                    for ordinal in range(1, 51)
                    if germinated[ordinal]
                    >= task_pipeline.MIN_GERMPRED_INPUT_FIRST_GERMINATED_COUNT
                ),
                None,
            )
            input_last_ordinal = (
                input_first_ordinal + 23 if input_first_ordinal is not None else None
            )
            monotonic_labels = all(
                not (
                    labels[ordinal - 1][index].endswith("_el")
                    and not labels[ordinal][index].endswith("_el")
                )
                for ordinal in range(2, 98)
                for index in range(10)
            )
            max_adjacent_center_shift = 0.0
            for ordinal in range(2, 98):
                for index in range(10):
                    a = center(anns[ordinal - 1]["objects"][index]["box"])
                    b = center(anns[ordinal]["objects"][index]["box"])
                    max_adjacent_center_shift = max(
                        max_adjacent_center_shift,
                        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5,
                    )
            input_centers_retained = input_first_ordinal is not None and all(
                contains(
                    anns[97]["objects"][index]["box"],
                    center(anns[input_first_ordinal]["objects"][index]["box"]),
                )
                for index in range(10)
            )
            area_first = (
                sum(area(item["box"]) for item in anns[input_first_ordinal]["objects"])
                if input_first_ordinal is not None
                else 0
            )
            area_input = (
                sum(area(item["box"]) for item in anns[input_last_ordinal]["objects"])
                if input_last_ordinal is not None
                else 0
            )
            area_target_first = sum(area(item["box"]) for item in anns[74]["objects"])
            area_target = sum(area(item["box"]) for item in anns[97]["objects"])
            quality = None
            quality_ok = True
            if input_first_ordinal is None:
                quality_ok = False
            else:
                endpoint_ordinals = (
                    input_first_ordinal,
                    input_last_ordinal,
                    74,
                    97,
                )
                grays = [image_cache[ordinal][2] for ordinal in endpoint_ordinals]
                quality = {
                    "input_first_last_ssim": task_pipeline._ssim(grays[0], grays[1]),
                    "input_first_last_mad": task_pipeline._mad(grays[0], grays[1]),
                    "target_first_last_ssim": task_pipeline._ssim(grays[2], grays[3]),
                    "target_first_last_mad": task_pipeline._mad(grays[2], grays[3]),
                    "full_first_last_ssim": task_pipeline._ssim(grays[0], grays[3]),
                    "full_first_last_mad": task_pipeline._mad(grays[0], grays[3]),
                }
                try:
                    task_pipeline._validate_sample_quality(quality)
                except ValueError:
                    quality_ok = False
            target_first_to_input_last_ratio = (
                area_target_first / area_input if area_input else 0.0
            )
            target_last_to_input_last_ratio = (
                area_target / area_input if area_input else 0.0
            )
            target_last_to_input_first_ratio = (
                area_target / area_first if area_first else 0.0
            )
            reasons = []
            for ok, reason in (
                (input_first_ordinal is not None, "no-visible-sprout-input-window"),
                (
                    input_first_ordinal is not None
                    and task_pipeline.MIN_GERMPRED_INPUT_FIRST_GERMINATED_COUNT
                    <= germinated[input_first_ordinal]
                    <= task_pipeline.MAX_GERMPRED_INPUT_FIRST_GERMINATED_COUNT,
                    "input-first-frame-lacks-small-visible-sprout",
                ),
                (germinated[97] >= 5, "target-insufficient-germination"),
                (
                    input_last_ordinal is not None
                    and germinated[97] >= germinated[input_last_ordinal],
                    "germinated-region-count-decreases",
                ),
                (
                    target_first_to_input_last_ratio
                    >= task_pipeline.MIN_GERMPRED_TARGET_FIRST_TO_INPUT_LAST_AREA_RATIO,
                    "target-start-insufficiently-larger-than-input-end",
                ),
                (
                    target_last_to_input_last_ratio
                    >= task_pipeline.MIN_GERMPRED_TARGET_LAST_TO_INPUT_LAST_AREA_RATIO,
                    "target-end-insufficiently-larger-than-input-end",
                ),
                (quality_ok, "visual-quality-floor"),
                (input_centers_retained, "input-seed-identity-not-retained"),
                (max_adjacent_center_shift <= 35.0, "annotation-order-instability"),
            ):
                if not ok:
                    reasons.append(reason)
            row = {
                "sequence_id": sequence,
                "status": "PASS" if not reasons else "FAIL",
                "reasons": reasons,
                "selected_window": {
                    "input_first_ordinal": input_first_ordinal,
                    "input_last_ordinal": input_last_ordinal,
                    "target_first_ordinal": 74,
                    "target_last_ordinal": 97,
                },
                "germinated_counts": {
                    "input_first": (
                        germinated[input_first_ordinal]
                        if input_first_ordinal is not None
                        else 0
                    ),
                    "input_last": (
                        germinated[input_last_ordinal]
                        if input_last_ordinal is not None
                        else 0
                    ),
                    "target_first": germinated[74],
                    "target_last": germinated[97],
                },
                "annotation_box_area": {
                    "input_first": area_first,
                    "input_last": area_input,
                    "target_first": area_target_first,
                    "target_last": area_target,
                    "target_first_to_input_last_ratio": target_first_to_input_last_ratio,
                    "target_last_to_input_last_ratio": target_last_to_input_last_ratio,
                    "target_last_to_input_first_ratio": target_last_to_input_first_ratio,
                },
                "object_count_all_frames": 10,
                "germination_labels_monotonic": monotonic_labels,
                "input_seed_centers_retained_in_target_boxes": input_centers_retained,
                "max_adjacent_object_center_shift_pixels": max_adjacent_center_shift,
                "quality": quality,
                "selection_score": (
                    target_first_to_input_last_ratio
                    + target_last_to_input_last_ratio
                ),
            }
            rows.append(row)
            if not reasons:
                frames = []
                for ordinal in list(
                    range(input_first_ordinal, input_last_ordinal + 1)
                ) + list(range(74, 98)):
                    data, _rgb, _gray, metrics = image_cache[ordinal]
                    frames.append({"ordinal": ordinal, "member": members[ordinal], **metrics})
                strict_frame_evidence[sequence] = {"frames": frames}

        strict = [row for row in rows if row["status"] == "PASS"]
        selected_ids = {
            row["sequence_id"]
            for row in sorted(
                strict,
                key=lambda row: (-row["selection_score"], row["sequence_id"]),
            )[:65]
        }
        selected = sorted(
            (row for row in strict if row["sequence_id"] in selected_ids),
            key=lambda row: row["sequence_id"],
        )
        selected_details = {
            row["sequence_id"]: strict_frame_evidence[row["sequence_id"]]
            for row in selected
        }
        all_raw_hashes = set()
        all_decoded_hashes = set()
        duplicate_raw = []
        duplicate_decoded = []
        for sequence, detail in selected_details.items():
            for frame in detail["frames"]:
                raw_sha = frame["sha256"]
                decoded_sha = frame["decoded_pixel_sha256"]
                if raw_sha in all_raw_hashes:
                    duplicate_raw.append((sequence, frame["ordinal"], raw_sha))
                if decoded_sha in all_decoded_hashes:
                    duplicate_decoded.append((sequence, frame["ordinal"], decoded_sha))
                all_raw_hashes.add(raw_sha)
                all_decoded_hashes.add(decoded_sha)
        output = {
            "schema": "task37-germpred-pearl-millet-capacity-audit/5",
            "status": "PASS" if len(selected) == 65 and not duplicate_raw and not duplicate_decoded else "FAIL",
            "archive": {
                "path": "GermPredDataset.zip",
                "bytes": args.archive.stat().st_size,
                "sha256": sha256_path(args.archive),
            },
            "candidate_sequence_count": len(rows),
            "strict_pass_sequence_count": len(strict),
            "selected_sequence_count": len(selected),
            "selected_raw_frame_count": len(selected) * 48,
            "unique_selected_raw_sha256_count": len(all_raw_hashes),
            "unique_selected_decoded_pixel_sha256_count": len(all_decoded_hashes),
            "duplicate_raw_hashes": duplicate_raw,
            "duplicate_decoded_hashes": duplicate_decoded,
            "selection_policy": {
                "input_ordinals": "earliest annotation-visible sprout through the next 23 consecutive captures",
                "target_ordinals": [74, 97],
                "full_input_frames": "dynamic 24-frame window beginning at the first capture with at least one pg_el annotation",
                "full_target_frames": "74-97",
                "capture_interval_seconds": 1800,
                "minimum_prompt_days": 1,
                "all_frames_object_count": 10,
                "input_first_germinated_count_range": [3, 5],
                "minimum_target_last_germinated_count": 5,
                "target_last_germinated_count_not_less_than_input_last": True,
                "germination_label_monotonicity": (
                    "audited and reported; the source annotations can change class labels, so "
                    "physical identity is gated by center retention and adjacent-box stability"
                ),
                "minimum_target_first_to_input_last_annotation_area_ratio": 1.5,
                "minimum_target_last_to_input_last_annotation_area_ratio": 2.0,
                "maximum_adjacent_object_center_shift_pixels": 35.0,
                "quality_policy": "Task 37 frozen non-static and full-span visual-change thresholds",
            },
            "selection_ranking": "top 65 strict sequences by target-first/input-last plus target-last/input-last annotation-area ratios, then freeze in sequence order",
            "selected_sequence_ids": [row["sequence_id"] for row in selected],
            "rows": rows,
            "selected_frame_evidence": selected_details,
        }
        path = args.output
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

        # Four endpoint captures per selected sequence for manual identity/growth inspection.
        cell_w, cell_h = 256, 282
        canvas = Image.new("RGB", (cell_w * 4, cell_h * len(selected)), "white")
        draw = ImageDraw.Draw(canvas)
        for row_index, row in enumerate(selected):
            sequence = row["sequence_id"]
            window = row["selected_window"]
            for col, ordinal in enumerate((
                window["input_first_ordinal"],
                window["input_last_ordinal"],
                74,
                97,
            )):
                image = Image.open(BytesIO(archive.read(names_by_sequence[sequence][ordinal]))).convert("RGB")
                image.thumbnail((cell_w, 250), Image.Resampling.LANCZOS)
                x = col * cell_w + (cell_w - image.width) // 2
                y = row_index * cell_h
                canvas.paste(image, (x, y))
                draw.text((col * cell_w + 4, y + 252), f"{sequence} f{ordinal}", fill="black")
        contact = args.contact_sheet
        contact.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(contact, quality=90)
        print(json.dumps({
            "status": output["status"],
            "candidate": len(rows),
            "strict_pass": len(strict),
            "selected": len(selected),
            "unique_raw": len(all_raw_hashes),
            "unique_decoded": len(all_decoded_hashes),
            "reason_counts": dict(Counter(reason for row in rows for reason in row["reasons"])),
            "output": str(path),
            "contact": str(contact),
        }, indent=2))
        return 0 if output["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
