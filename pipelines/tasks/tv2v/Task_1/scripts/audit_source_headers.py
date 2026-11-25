#!/usr/bin/env python3
"""Run a bounded, read-only header/privacy probe across Task_1 sources."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import boto3


HEADER_RANGE = "bytes=0-65535"
SUSPICIOUS_TEXT = re.compile(
    rb"(patient[\s_-]*name|birth[\s_-]*date|e-?mail|@[a-z0-9.-]+\.[a-z]{2,})",
    re.IGNORECASE,
)
SUSPICIOUS_PATH = re.compile(
    r"(@|patient[\s_-]*name|birth[\s_-]*date)",
    re.IGNORECASE,
)


def load_manifest(path: Path) -> tuple[dict[str, list[dict[str, Any]]], str]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for raw_line in stream:
            digest.update(raw_line)
            record = json.loads(raw_line)
            by_source[record["source_id"]].append(record)
    return dict(by_source), digest.hexdigest()


def evenly_spaced(values: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    values = sorted(values, key=lambda item: item["relative_key"])
    if len(values) <= count:
        return values
    if count == 1:
        return [values[0]]
    indices = [round(index * (len(values) - 1) / (count - 1)) for index in range(count)]
    return [values[index] for index in indices]


def input_selector(source_id: str) -> Callable[[str], bool]:
    rules: dict[str, Callable[[str], bool]] = {
        "cvc300": lambda key: key.startswith("images/") and key.endswith(".png"),
        "ctc_fluo_n2dl_hela": lambda key: "/01/t" in key or "/02/t" in key,
        "phc_c2dh_u373": lambda key: key.startswith("images/") and key.endswith(".tif"),
        "hcc_tace_seg": lambda key: key.startswith("images/") and key.endswith(".zip"),
        "lits_msd_task03": lambda key: "imagesTr/" in key and key.endswith(".nii.gz"),
        "totalsegmentator_v2": lambda key: key.endswith("/ct.nii.gz"),
        "msd_task02_heart": lambda key: key.startswith("images/"),
        "msd_task04_hippocampus": lambda key: key.startswith("images/"),
        "msd_task09_spleen": lambda key: key.startswith("images/"),
        "amos22": lambda key: key.startswith(("imagesTr/", "imagesVa/"))
        and key.endswith(".nii.gz"),
        "brats": lambda key: key.endswith("_flair.nii.gz"),
        "camus": lambda key: key.endswith(".nii.gz") and not key.endswith("_gt.nii.gz"),
        "emidec": lambda key: "/npy_imgs/" in key,
        "promise12": lambda key: "/npy_imgs/" in key,
        "crossmoda2022": lambda key: "/npy_imgs/" in key,
        "msd_task05_prostate": lambda key: "/npy_imgs/" in key,
        "msd_task06_lung": lambda key: "/npy_imgs/" in key,
        "msd_task07_pancreas": lambda key: "/npy_imgs/" in key,
        "msd_task10_colon": lambda key: "/npy_imgs/" in key,
        "kits23": lambda key: "KiTS23/Images/" in key,
        "flare22": lambda key: "FLARE22Train/images/" in key,
    }
    return rules[source_id]


def nifti_probe(data: bytes) -> dict[str, Any]:
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    header = decompressor.decompress(data, 352)
    if len(header) < 348:
        return {"format": "nifti-gzip", "valid": False, "reason": "short decompressed header"}
    little = struct.unpack("<I", header[:4])[0]
    big = struct.unpack(">I", header[:4])[0]
    if little == 348:
        endian = "little"
    elif big == 348:
        endian = "big"
    else:
        return {"format": "nifti-gzip", "valid": False, "reason": "sizeof_hdr is not 348"}
    text_fields = {
        "descrip": header[148:228].rstrip(b"\x00 "),
        "aux_file": header[228:252].rstrip(b"\x00 "),
        "intent_name": header[328:344].rstrip(b"\x00 "),
    }
    joined = b"\n".join(text_fields.values())
    return {
        "format": "nifti-gzip",
        "valid": True,
        "endian": endian,
        "nonempty_text_fields": sorted(name for name, value in text_fields.items() if value),
        "text_sha256": hashlib.sha256(joined).hexdigest(),
        "suspicious_text_match": bool(SUSPICIOUS_TEXT.search(joined)),
    }


def npy_probe(data: bytes) -> dict[str, Any]:
    if not data.startswith(b"\x93NUMPY") or len(data) < 10:
        return {"format": "npy", "valid": False}
    major = data[6]
    if major == 1:
        header_length = struct.unpack("<H", data[8:10])[0]
        start = 10
    elif major in (2, 3):
        header_length = struct.unpack("<I", data[8:12])[0]
        start = 12
    else:
        return {"format": "npy", "valid": False, "reason": f"unsupported version {major}"}
    header = data[start : start + header_length]
    return {
        "format": "npy",
        "valid": len(header) == header_length,
        "version_major": major,
        "header_sha256": hashlib.sha256(header).hexdigest(),
        "suspicious_text_match": bool(SUSPICIOUS_TEXT.search(header)),
    }


def signature_probe(key: str, data: bytes) -> dict[str, Any]:
    lower = key.lower()
    if lower.endswith(".nii.gz"):
        return nifti_probe(data)
    if lower.endswith(".npy"):
        return npy_probe(data)
    signatures = {
        ".png": (b"\x89PNG\r\n\x1a\n", "png"),
        ".zip": (b"PK", "zip"),
    }
    for suffix, (signature, name) in signatures.items():
        if lower.endswith(suffix):
            return {"format": name, "valid": data.startswith(signature)}
    if lower.endswith((".tif", ".tiff")):
        return {
            "format": "tiff",
            "valid": data.startswith((b"II*\x00", b"MM\x00*")),
        }
    return {"format": "other", "valid": bool(data)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-source", type=int, default=3)
    args = parser.parse_args()

    by_source, manifest_hash = load_manifest(args.manifest)
    client = boto3.client("s3")
    results: dict[str, Any] = {}
    blockers: list[str] = []

    for source_id in sorted(by_source):
        records = by_source[source_id]
        selected = evenly_spaced(
            [
                record
                for record in records
                if input_selector(source_id)(record["relative_key"])
            ],
            args.samples_per_source,
        )
        probes = []
        for record in selected:
            source = record["source"]
            data = client.get_object(
                Bucket=source["bucket"],
                Key=source["key"],
                Range=HEADER_RANGE,
            )["Body"].read()
            probe = signature_probe(record["relative_key"], data)
            probe["relative_key"] = record["relative_key"]
            probe["read_bytes"] = len(data)
            probes.append(probe)

        invalid = [probe["relative_key"] for probe in probes if not probe["valid"]]
        suspicious_headers = [
            probe["relative_key"]
            for probe in probes
            if probe.get("suspicious_text_match")
        ]
        suspicious_paths = [
            record["relative_key"]
            for record in records
            if SUSPICIOUS_PATH.search(record["relative_key"])
        ]
        zero_byte = [
            record["relative_key"] for record in records if int(record["size"]) == 0
        ]
        status = (
            "PASS"
            if selected
            and not invalid
            and not suspicious_headers
            and not suspicious_paths
            and not zero_byte
            else "BLOCK"
        )
        if status != "PASS":
            blockers.append(source_id)
        result: dict[str, Any] = {
            "status": status,
            "manifest_objects": len(records),
            "zero_byte_objects": zero_byte,
            "suspicious_path_matches": suspicious_paths,
            "sampled_input_headers": probes,
            "suspicious_sampled_header_matches": suspicious_headers,
        }
        if source_id == "hcc_tace_seg":
            result["privacy_basis"] = (
                "TCIA de-identified collection; the no-re-identification policy remains mandatory"
            )
            result["zip_probe_scope"] = (
                "ZIP signatures only; DICOM de-identification relies on the TCIA collection record"
            )
        if source_id == "totalsegmentator_v2":
            result["sensitive_metadata_policy"] = {
                "source_file": "meta.csv",
                "observed_fields": [
                    "age",
                    "gender",
                    "institute",
                    "study_type",
                    "pathology",
                    "pathology_location",
                ],
                "sample_metadata_rule": "do not propagate these fields into Task_1 sample metadata",
            }
        results[source_id] = result

    report = {
        "schema_version": "tv2v-source-header-audit/0.1-draft",
        "audit_date": "2026-07-26",
        "scope": (
            "all-object zero-byte/path scan plus three evenly spaced, 64 KiB maximum input-header "
            "probes per source family"
        ),
        "task_id": "Task_1_medical_segmentation",
        "manifest_uncompressed_sha256": manifest_hash,
        "source_count": len(results),
        "results": results,
        "blockers": sorted(blockers),
        "status": "PASS" if not blockers and len(results) == 21 else "BLOCK",
        "limitations": [
            "This bounded probe is not a full-byte checksum or clinical privacy certification.",
            "HCC ZIP-contained DICOM headers are not unpacked by this local audit.",
            "Reference-only sources remain subject to their upstream access and privacy conditions.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "blockers": report["blockers"]}))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
