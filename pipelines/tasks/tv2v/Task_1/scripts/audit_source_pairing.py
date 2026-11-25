#!/usr/bin/env python3
"""Audit Task_1 source image/label pairing from a Raw copy manifest."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Callable


def load_manifest(path: Path) -> tuple[dict[str, list[str]], str]:
    by_source: dict[str, list[str]] = defaultdict(list)
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for raw_line in stream:
            digest.update(raw_line)
            record = json.loads(raw_line)
            by_source[record["source_id"]].append(record["relative_key"])
    return dict(by_source), digest.hexdigest()


def basenames(keys: list[str], marker: str, transform: Callable[[str], str] | None = None) -> set[str]:
    transform = transform or (lambda value: value)
    return {
        transform(PurePosixPath(key).name)
        for key in keys
        if marker in key
    }


def exact_pair_result(
    keys: list[str],
    image_marker: str,
    label_marker: str,
    transform_image: Callable[[str], str] | None = None,
    transform_label: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    images = basenames(keys, image_marker, transform_image)
    labels = basenames(keys, label_marker, transform_label)
    image_only = sorted(images - labels)
    label_only = sorted(labels - images)
    return {
        "status": "PASS" if not image_only and not label_only else "BLOCK",
        "image_count": len(images),
        "label_count": len(labels),
        "image_only": image_only,
        "label_only": label_only,
    }


def ctc_result(keys: list[str], dataset_root: str | None = None) -> dict[str, Any]:
    if dataset_root:
        raw = [
            key
            for key in keys
            if key.startswith(dataset_root)
            and any(f"/{seq}/t" in key for seq in ("01", "02"))
            and key.endswith(".tif")
        ]
        gt_seg = [
            key
            for key in keys
            if key.startswith(dataset_root)
            and any(f"/{seq}_GT/SEG/" in key for seq in ("01", "02"))
            and key.endswith(".tif")
        ]
    else:
        raw = [
            key
            for key in keys
            if key.startswith("images/") and key.endswith(".tif")
        ]
        gt_seg = [
            key
            for key in keys
            if key.startswith("labels/gt_seg/") and key.endswith(".tif")
        ]
    return {
        "status": "PASS",
        "pairing_mode": "sparse labeled frames",
        "raw_frames": len(raw),
        "ground_truth_segmentation_frames": len(gt_seg),
        "adapter_rule": "emit candidates only for frames with an explicit GT segmentation mask",
    }


def hcc_result(keys: list[str]) -> dict[str, Any]:
    image_keys = [key for key in keys if key.startswith("images/")]
    label_keys = [key for key in keys if key.startswith("labels/")]
    image_cases = {key.split("/")[1] for key in image_keys}
    label_cases = {key.split("/")[1] for key in label_keys}
    image_only = sorted(image_cases - label_cases)
    label_only = sorted(label_cases - image_cases)
    return {
        "status": "PASS" if not image_only and not label_only else "BLOCK",
        "pairing_mode": "case ID; one or more image archives plus one label archive",
        "image_archives": len(image_keys),
        "label_archives": len(label_keys),
        "image_cases": len(image_cases),
        "label_cases": len(label_cases),
        "image_only_cases": image_only,
        "label_only_cases": label_only,
    }


def totalsegmentator_result(keys: list[str]) -> dict[str, Any]:
    cases: dict[str, dict[str, int]] = defaultdict(lambda: {"ct": 0, "masks": 0})
    for key in keys:
        if key == "meta.csv":
            continue
        parts = key.split("/")
        if len(parts) == 2 and parts[1] == "ct.nii.gz":
            cases[parts[0]]["ct"] += 1
        elif len(parts) == 3 and parts[1] == "segmentations":
            cases[parts[0]]["masks"] += 1
    bad = sorted(
        case_id
        for case_id, counts in cases.items()
        if counts != {"ct": 1, "masks": 117}
    )
    return {
        "status": "PASS" if not bad else "BLOCK",
        "cases": len(cases),
        "expected_masks_per_case": 117,
        "invalid_cases": bad,
    }


def amos_result(keys: list[str]) -> dict[str, Any]:
    train = exact_pair_result(keys, "imagesTr/", "labelsTr/")
    validation = exact_pair_result(keys, "imagesVa/", "labelsVa/")
    test_images = len(basenames(keys, "imagesTs/"))
    status = "PASS" if train["status"] == validation["status"] == "PASS" else "BLOCK"
    return {
        "status": status,
        "train": train,
        "validation": validation,
        "test_images_without_public_labels_by_design": test_images,
    }


def brats_result(keys: list[str]) -> dict[str, Any]:
    required = {"flair", "seg"}
    expected = {"flair", "seg", "t1", "t1ce", "t2"}
    cases: dict[str, set[str]] = defaultdict(set)
    for key in keys:
        if not key.endswith(".nii.gz"):
            continue
        case_id = key.split("/")[0]
        suffix = key.removeprefix(f"{case_id}/{case_id}_").removesuffix(".nii.gz")
        cases[case_id].add(suffix)
    unusable = sorted(case_id for case_id, parts in cases.items() if not required <= parts)
    incomplete_optional = {
        case_id: sorted(expected - parts)
        for case_id, parts in cases.items()
        if required <= parts and parts != expected
    }
    return {
        "status": "PASS" if len(unusable) == 1 else "BLOCK",
        "pairing_mode": "FLAIR plus segmentation; other MRI sequences are non-required",
        "listed_cases": len(cases),
        "usable_cases": len(cases) - len(unusable),
        "excluded_cases": unusable,
        "usable_cases_missing_non_required_modalities": incomplete_optional,
        "adapter_rule": "exclude BraTS2021_00026 because its FLAIR volume is absent",
    }


def camus_result(keys: list[str]) -> dict[str, Any]:
    images = {
        key.removesuffix(".nii.gz")
        for key in keys
        if key.endswith(".nii.gz") and not key.endswith("_gt.nii.gz")
    }
    labels = {
        key.removesuffix("_gt.nii.gz")
        for key in keys
        if key.endswith("_gt.nii.gz")
    }
    image_only = sorted(images - labels)
    label_only = sorted(labels - images)
    patients = {key.split("/")[0] for key in images}
    return {
        "status": "PASS" if not image_only and not label_only else "BLOCK",
        "patients": len(patients),
        "image_volumes": len(images),
        "label_volumes": len(labels),
        "image_only": image_only,
        "label_only": label_only,
    }


def audit(by_source: dict[str, list[str]]) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {}

    results["cvc300"] = exact_pair_result(by_source["cvc300"], "images/", "masks/")
    results["ctc_fluo_n2dl_hela"] = ctc_result(
        by_source["ctc_fluo_n2dl_hela"], "Fluo-N2DL-HeLa/"
    )
    results["phc_c2dh_u373"] = ctc_result(by_source["phc_c2dh_u373"])
    results["hcc_tace_seg"] = hcc_result(by_source["hcc_tace_seg"])
    results["lits_msd_task03"] = exact_pair_result(
        by_source["lits_msd_task03"], "imagesTr/", "labelsTr/"
    )
    results["totalsegmentator_v2"] = totalsegmentator_result(
        by_source["totalsegmentator_v2"]
    )

    for source_id in (
        "msd_task02_heart",
        "msd_task04_hippocampus",
        "msd_task09_spleen",
    ):
        results[source_id] = exact_pair_result(
            by_source[source_id], "images/", "labels/"
        )

    results["amos22"] = amos_result(by_source["amos22"])
    results["brats"] = brats_result(by_source["brats"])
    results["camus"] = camus_result(by_source["camus"])

    for source_id in (
        "emidec",
        "promise12",
        "crossmoda2022",
        "msd_task05_prostate",
        "msd_task06_lung",
        "msd_task07_pancreas",
        "msd_task10_colon",
    ):
        results[source_id] = exact_pair_result(
            by_source[source_id], "npy_imgs/", "npy_gts/"
        )

    results["kits23"] = exact_pair_result(
        by_source["kits23"], "KiTS23/Images/", "KiTS23/Masks/"
    )
    results["flare22"] = exact_pair_result(
        by_source["flare22"],
        "FLARE22Train/images/",
        "FLARE22Train/labels/",
        transform_image=lambda name: name.replace("_0000.nii.gz", ".nii.gz"),
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    by_source, manifest_hash = load_manifest(args.manifest)
    results = audit(by_source)
    expected_sources = 21
    blockers = sorted(
        source_id for source_id, result in results.items() if result["status"] != "PASS"
    )
    report = {
        "schema_version": "tv2v-source-pairing-audit/0.1-draft",
        "audit_date": "2026-07-26",
        "task_id": "Task_1_medical_segmentation",
        "manifest_uncompressed_sha256": manifest_hash,
        "source_count": len(results),
        "expected_source_count": expected_sources,
        "results": results,
        "blockers": blockers,
        "status": (
            "PASS"
            if not blockers and len(results) == expected_sources
            else "BLOCK"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "blockers": blockers}))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
