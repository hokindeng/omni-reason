#!/usr/bin/env python3
"""Re-audit every frozen Task 37 continuity endpoint without materializing Raw."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import pipeline as task_pipeline  # noqa: E402
from src.pipeline.config import RAW_PREFIX  # noqa: E402
from src.pipeline.continuity import (  # noqa: E402
    measure_encoded_continuity,
    profile_for_release,
)


BUCKET = "__OMNI_TV2V_BUCKET__"
KEY_PREFIX = RAW_PREFIX.removeprefix(f"s3://{BUCKET}/")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _error_code(error: Exception) -> str:
    response = getattr(error, "response", {})
    if not isinstance(response, dict):
        return ""
    details = response.get("Error", {})
    return str(details.get("Code", "")) if isinstance(details, dict) else ""


def _get_exact_frame(client: Any, frame: dict[str, Any]) -> bytes:
    request = {
        "Bucket": BUCKET,
        "Key": KEY_PREFIX + frame["relative_key"],
        "VersionId": frame["version_id"],
    }
    try:
        response = client.get_object(**request)
    except Exception as error:
        if _error_code(error) not in {"AccessDenied", "403"}:
            raise
        request.pop("VersionId")
        response = client.get_object(**request)
    body = response["Body"]
    try:
        data = body.read()
    finally:
        body.close()
    if response.get("VersionId") != frame["version_id"]:
        raise ValueError("Raw frame VersionId drift")
    if len(data) != frame["bytes"] or hashlib.sha256(data).hexdigest() != frame["sha256"]:
        raise ValueError("Raw frame exact identity drift")
    return data


def _normalized_crop(data: bytes, crop_box: list[int]) -> Image.Image:
    with Image.open(BytesIO(data)) as opened:
        normalized = opened.convert("RGB").resize(
            (task_pipeline.WIDTH, task_pipeline.HEIGHT), Image.Resampling.BOX
        )
    return normalized.crop(tuple(crop_box))


def _gray_pixels(image: Image.Image) -> bytes:
    scale = min(128 / image.width, 72 / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.BOX).convert("L")
    canvas = Image.new("L", (128, 72), 0)
    canvas.paste(resized, ((128 - width) // 2, (72 - height) // 2))
    return canvas.tobytes()


def _green_fraction(image: Image.Image) -> float:
    pixels = image.tobytes()
    selected = 0
    for offset in range(0, len(pixels), 3):
        red, green, blue = pixels[offset : offset + 3]
        if (
            green > 35
            and 2 * green - red - blue > 18
            and green > red * 1.04
            and green > blue * 1.04
        ):
            selected += 1
    return selected / (len(pixels) // 3)


def _measure_endpoint_metrics(
    endpoint_data: list[bytes], crop_box: list[int]
) -> tuple[dict[str, float], dict[str, float]]:
    images = [_normalized_crop(data, crop_box) for data in endpoint_data]
    fractions = [_green_fraction(image) for image in images]
    input_first, input_last, target_first, target_last = fractions
    semantic_quality = {
        "input_first_green_fraction": input_first,
        "input_last_green_fraction": input_last,
        "target_first_green_fraction": target_first,
        "target_last_green_fraction": target_last,
        "boundary_green_delta": target_first - input_last,
        "boundary_green_ratio": target_first / max(input_last, 1e-6),
        "full_green_delta": target_last - input_first,
        "full_green_ratio": target_last / max(input_first, 1e-6),
    }
    grays = [_gray_pixels(image) for image in images]
    quality = {
        "input_first_last_ssim": task_pipeline._ssim(grays[0], grays[1]),
        "input_first_last_mad": task_pipeline._mad(grays[0], grays[1]),
        "target_first_last_ssim": task_pipeline._ssim(grays[2], grays[3]),
        "target_first_last_mad": task_pipeline._mad(grays[2], grays[3]),
        "full_first_last_ssim": task_pipeline._ssim(grays[0], grays[3]),
        "full_first_last_mad": task_pipeline._mad(grays[0], grays[3]),
    }
    return semantic_quality, quality


def _metrics_match(actual: dict[str, float], expected: Any) -> bool:
    return isinstance(expected, dict) and set(actual) == set(expected) and all(
        isinstance(expected[key], (int, float))
        and math.isclose(actual[key], expected[key], rel_tol=0, abs_tol=1e-12)
        for key in actual
    )


def _audit_source(source: dict[str, Any]) -> dict[str, Any]:
    import botocore.session
    from botocore.config import Config

    client = botocore.session.get_session().create_client(
        "s3",
        region_name="us-east-2",
        config=Config(
            max_pool_connections=4,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    endpoint_frames = [
        source["input_frames"][0],
        source["input_frames"][-1],
        source["target_frames"][0],
        source["target_frames"][-1],
    ]
    endpoint_data = [_get_exact_frame(client, frame) for frame in endpoint_frames]
    semantic_quality, quality = _measure_endpoint_metrics(
        endpoint_data, source["crop_box"]
    )
    profile = profile_for_release(source["release_id"])
    if profile == "commons-continuous-fixed-camera":
        continuity = task_pipeline._continuous_video_continuity(source)
    elif profile == "commons-recorded-photo-fixed-camera":
        continuity = task_pipeline._recorded_photo_continuity(source)
    elif profile == "mendeley-annotated-petri-dish":
        continuity = task_pipeline._germpred_annotation_continuity(source)
    else:
        continuity = measure_encoded_continuity(
            endpoint_data[1],
            endpoint_data[3],
            profile=profile,
            crop_box=source["crop_box"],
        )
    errors: list[str] = []
    try:
        task_pipeline._validate_sample_quality(quality)
    except ValueError as error:
        errors.append(str(error))
    try:
        task_pipeline._validate_semantic_quality(
            semantic_quality,
            profile=source["semantic_profile"],
            sample_quality=quality,
            horti=source["release_id"].startswith("horti-"),
        )
    except ValueError as error:
        errors.append(str(error))
    try:
        task_pipeline._validate_continuity_quality(continuity)
    except ValueError as error:
        errors.append(str(error))
    return {
        "index": source["index"],
        "source_id": source["source_id"],
        "release_id": source["release_id"],
        "sequence_id": source["sequence_id"],
        "crop_box": source["crop_box"],
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "inventory_quality_match": _metrics_match(quality, source.get("quality")),
        "inventory_semantic_quality_match": _metrics_match(
            semantic_quality, source.get("semantic_quality")
        ),
        "inventory_continuity_match": continuity == source.get("continuity_quality"),
        "quality": quality,
        "semantic_quality": semantic_quality,
        "input_endpoint": {
            key: source["input_frames"][-1][key]
            for key in ("relative_key", "version_id", "bytes", "sha256")
        },
        "target_endpoint": {
            key: source["target_frames"][-1][key]
            for key in ("relative_key", "version_id", "bytes", "sha256")
        },
        "metric_endpoints": [
            {
                "role": role,
                **{
                    key: frame[key]
                    for key in ("relative_key", "version_id", "bytes", "sha256")
                },
            }
            for role, frame in zip(
                ("input_first", "input_last", "target_first", "target_last"),
                endpoint_frames,
                strict=True,
            )
        ],
        "continuity_quality": continuity,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--indices",
        help="Optional comma-separated frozen indices for a bounded diagnostic run.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    sources = inventory.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("inventory has no frozen sources")
    inventory_sample_count = len(sources)
    if args.indices:
        try:
            indices = [int(value) for value in args.indices.split(",")]
        except ValueError as error:
            raise ValueError("--indices must contain comma-separated integers") from error
        if (
            not indices
            or indices != sorted(set(indices))
            or indices[0] < 0
            or indices[-1] >= inventory_sample_count
        ):
            raise ValueError("--indices must be unique ordered frozen indices")
        sources = [sources[index] for index in indices]

    results: list[dict[str, Any]] = []
    worker_failures: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_audit_source, source): source for source in sources}
        for completed, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                results.append(future.result())
            except Exception as error:  # noqa: BLE001 - retain exact failed identity
                worker_failures.append(
                    {
                        "index": source.get("index"),
                        "source_id": source.get("source_id"),
                        "release_id": source.get("release_id"),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            if completed % 25 == 0 or completed == len(futures):
                failed = sum(row["status"] == "FAIL" for row in results)
                print(
                    f"audited={completed}/{len(futures)} "
                    f"continuity_failures={failed} worker_failures={len(worker_failures)}",
                    flush=True,
                )
    results.sort(key=lambda row: row["index"])
    failures = [row for row in results if row["status"] == "FAIL"]
    status = "PASS" if not failures and not worker_failures else "FAIL"
    payload = {
        "schema": "task37-selected-pot-slot-continuity-audit/2",
        "status": status,
        "inventory": {
            "path": args.inventory.name,
            "bytes": args.inventory.stat().st_size,
            "sha256": _sha256(args.inventory),
        },
        "sample_count": len(sources),
        "endpoint_count": len(sources) * 2,
        "metric_endpoint_count": len(sources) * 4,
        "inventory_sample_count": inventory_sample_count,
        "audited_count": len(results),
        "pass_count": sum(row["status"] == "PASS" for row in results),
        "fail_count": len(failures),
        "worker_failure_count": len(worker_failures),
        "worker_failures": worker_failures,
        "quality_metric_drift_count": sum(
            not row["inventory_quality_match"] for row in results
        ),
        "semantic_metric_drift_count": sum(
            not row["inventory_semantic_quality_match"] for row in results
        ),
        "continuity_metric_drift_count": sum(
            not row["inventory_continuity_match"] for row in results
        ),
        "samples": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": status,
                "sample_count": len(sources),
                "pass_count": payload["pass_count"],
                "fail_count": payload["fail_count"],
                "worker_failure_count": payload["worker_failure_count"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
