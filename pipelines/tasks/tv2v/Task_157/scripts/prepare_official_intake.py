#!/usr/bin/env python3
"""Read-only VISOR/Task 18 intake and local annotation cache preparation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.request

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    ANNOTATION_RAW_PREFIX,
    CORRECTION_EXCLUDED_VIDEO_IDS,
    REUSED_VIDEO_PREFIX,
)

DEPOSIT = "https://data.bris.ac.uk/datasets/2v6cgv1x04ol22qp9rm9x2j6a7"
DATASET_PAGES = {
    "train": "https://data.bris.ac.uk/data/dataset/a303c84f43214cdb0f31d53f51aa4786",
    "val": "https://data.bris.ac.uk/data/dataset/5a6fb311a4df28d6004f61e8eee9e56a",
}
EXPECTED_RELEASE_COUNTS = {"train": 115, "val": 43}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--aws-profile", required=True)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def _request(url: str, *, method: str = "GET", attempts: int = 4) -> Any:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url, method=method, headers={"User-Agent": "tv2v-task157-intake/1"}
            )
            return urllib.request.urlopen(request, timeout=180)
        except Exception:
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def discover() -> dict[str, list[str]]:
    result = {}
    for split, url in DATASET_PAGES.items():
        with _request(url) as response:
            html = response.read().decode("utf-8", "replace")
        names = sorted(
            set(re.findall(r"(P\d{2}_\d{2,3})_interpolations\.zip", html))
        )
        if len(names) != EXPECTED_RELEASE_COUNTS[split]:
            raise ValueError(
                f"official {split} dense resource count changed: {len(names)} != "
                f"{EXPECTED_RELEASE_COUNTS[split]}"
            )
        result[split] = names
    return result


def _urls(split: str, video_id: str) -> dict[str, str]:
    participant = video_id.split("_", 1)[0]
    return {
        "sparse_annotations": (
            f"{DEPOSIT}/GroundTruth-SparseAnnotations/annotations/{split}/{video_id}.json"
        ),
        "dense_annotations": (
            f"{DEPOSIT}/Interpolations-DenseAnnotations/{split}/"
            f"{video_id}_interpolations.zip"
        ),
        "sparse_rgb": (
            f"{DEPOSIT}/GroundTruth-SparseAnnotations/rgb_frames/{split}/"
            f"{participant}/{video_id}.zip"
        ),
    }


def _destinations(root: Path, video_id: str) -> dict[str, Path]:
    directory = root / "raw" / video_id
    return {
        "sparse_annotations": directory / f"{video_id}.json",
        "dense_annotations": directory / f"{video_id}_interpolations.zip",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_name(f".{destination.name}.partial")
        if temporary.exists():
            raise FileExistsError(f"stale partial download: {temporary}")
        try:
            with _request(url) as response, temporary.open("wb") as stream:
                expected = int(response.headers["Content-Length"])
                etag = response.headers.get("ETag", "official-http-no-etag")
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if temporary.stat().st_size != expected:
                raise ValueError(f"HTTP byte mismatch: {url}")
            temporary.rename(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    with _request(url, method="HEAD") as response:
        expected = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag", "official-http-no-etag")
    if destination.stat().st_size != expected:
        raise ValueError(f"cached HTTP byte mismatch: {destination}")
    return {
        "official_url": url,
        "bytes": expected,
        "sha256": _sha256(destination),
        "official_http_etag": etag,
        "local_path": str(destination),
    }


def _head(url: str) -> dict[str, Any]:
    with _request(url, method="HEAD") as response:
        return {
            "official_url": url,
            "bytes": int(response.headers["Content-Length"]),
            "sha256": None,
            "official_http_etag": response.headers.get("ETag", "official-http-no-etag"),
        }


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    release = discover()
    selected = [
        (split, video_id)
        for split in ("train", "val")
        for video_id in release[split]
        if video_id not in CORRECTION_EXCLUDED_VIDEO_IDS
    ]
    expected_selected = sum(EXPECTED_RELEASE_COUNTS.values()) - len(
        CORRECTION_EXCLUDED_VIDEO_IDS
    )
    if len(selected) != expected_selected:
        raise ValueError(f"unexpected corrected-scope video count: {len(selected)}")

    downloaded: dict[tuple[str, str], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for split, video_id in selected:
            urls = _urls(split, video_id)
            destinations = _destinations(args.output_root, video_id)
            for name in ("sparse_annotations", "dense_annotations"):
                futures[
                    executor.submit(_download, urls[name], destinations[name])
                ] = (split, video_id, name)
        for completed, future in enumerate(as_completed(futures), start=1):
            split, video_id, name = futures[future]
            downloaded.setdefault((split, video_id), {})[name] = future.result()
            if completed % 25 == 0 or completed == len(futures):
                print(f"downloaded {completed}/{len(futures)} annotation resources", flush=True)

    session = boto3.Session(profile_name=args.aws_profile)
    s3 = session.client("s3")
    records = []
    release_records = []
    for split, video_id in selected:
        urls = _urls(split, video_id)
        rgb = _head(urls["sparse_rgb"])
        participant = video_id.split("_", 1)[0]
        video_key = f"raw/taxonomy/Task_18_cooking_next/EPIC-KITCHENS-100/{participant}/videos/{video_id}.MP4"
        video_head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=video_key)
        video = {
            "uri": f"s3://__OMNI_TV2V_BUCKET__/{video_key}",
            "bytes": int(video_head["ContentLength"]),
            "sha256": None,
            "etag": str(video_head["ETag"]),
            "version_id": video_head.get("VersionId"),
        }
        artifacts = downloaded[(split, video_id)]
        planned = {}
        for name, suffix in (
            (
                "sparse_annotations",
                f"GroundTruth-SparseAnnotations/annotations/{split}/{video_id}.json",
            ),
            (
                "dense_annotations",
                f"Interpolations-DenseAnnotations/{split}/{video_id}_interpolations.zip",
            ),
        ):
            item = artifacts[name]
            planned[name] = {
                "uri": ANNOTATION_RAW_PREFIX + suffix,
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "etag": item["official_http_etag"],
                "version_id": None,
            }
        planned["sparse_rgb"] = {
            "uri": (
                ANNOTATION_RAW_PREFIX
                + f"GroundTruth-SparseAnnotations/rgb_frames/{split}/{participant}/{video_id}.zip"
            ),
            "bytes": rgb["bytes"],
            "sha256": None,
            "etag": rgb["official_http_etag"],
            "version_id": None,
        }
        records.append(
            {
                "split": split,
                "video_id": video_id,
                "video": video,
                **planned,
            }
        )
        release_records.append(
            {
                "split": split,
                "video_id": video_id,
                "video": video,
                **artifacts,
                "sparse_rgb": rgb,
            }
        )

    source_inventory = {
        "schema_version": "task157-visor-source-inventory/1",
        "status": "planned-annotation-s3-identity; not formal until staged and re-headed",
        "records": records,
    }
    release_inventory = {
        "schema_version": "task157-visor-official-release-intake/1",
        "official_release_counts": EXPECTED_RELEASE_COUNTS,
        "excluded_uncorrected_video_ids": sorted(CORRECTION_EXCLUDED_VIDEO_IDS),
        "selected_video_count": len(selected),
        "raw_reuse_prefix": REUSED_VIDEO_PREFIX,
        "records": release_records,
    }
    for name, value in (
        ("source_inventory_planned.json", source_inventory),
        ("official_release_inventory.json", release_inventory),
    ):
        (args.output_root / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({"videos": len(selected), "annotation_files": len(futures)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
