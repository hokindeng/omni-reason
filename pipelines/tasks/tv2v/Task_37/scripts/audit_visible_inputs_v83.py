#!/usr/bin/env python3
"""Exact-VersionId endpoint audit for Task 37 visible-Input semantics."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from botocore.exceptions import ConnectionClosedError, ReadTimeoutError
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import HEIGHT, RAW_PREFIX, WIDTH  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
KEY_PREFIX = RAW_PREFIX.removeprefix(f"s3://{BUCKET}/")
ROLES = ("input_first", "input_last", "target_first", "target_last")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def render_image(payload: bytes, crop_box: list[int]) -> Image.Image:
    with Image.open(BytesIO(payload)) as opened:
        normalized = opened.convert("RGB").resize(
            (WIDTH, HEIGHT), Image.Resampling.BOX
        )
    cropped = normalized.crop(tuple(crop_box))
    scale = min(WIDTH / cropped.width, HEIGHT / cropped.height)
    width = max(1, round(cropped.width * scale))
    height = max(1, round(cropped.height * scale))
    resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "black")
    canvas.paste(resized, ((WIDTH - width) // 2, (HEIGHT - height) // 2))
    return canvas


def component_summary(mask: np.ndarray) -> dict[str, Any]:
    reduced = np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (WIDTH // 2, HEIGHT // 2), Image.Resampling.NEAREST
        )
    ) > 0
    seen = np.zeros(reduced.shape, dtype=bool)
    sizes: list[int] = []
    height, width = reduced.shape
    for y in range(height):
        for x in range(width):
            if not reduced[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            size = 0
            while stack:
                current_y, current_x = stack.pop()
                size += 1
                for delta_y in (-1, 0, 1):
                    for delta_x in (-1, 0, 1):
                        next_y = current_y + delta_y
                        next_x = current_x + delta_x
                        if (
                            0 <= next_y < height
                            and 0 <= next_x < width
                            and reduced[next_y, next_x]
                            and not seen[next_y, next_x]
                        ):
                            seen[next_y, next_x] = True
                            stack.append((next_y, next_x))
            sizes.append(size)
    sizes.sort(reverse=True)
    return {
        "largest_component_pixels_at_256x144": sizes[0] if sizes else 0,
        "component_count_at_least_4_pixels": sum(size >= 4 for size in sizes),
        "component_count_at_least_16_pixels": sum(size >= 16 for size in sizes),
    }


def image_metrics(image: Image.Image) -> dict[str, Any]:
    pixels = np.asarray(image, dtype=np.int16)
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    strict_green = (
        (green >= 55)
        & (2 * green - red - blue >= 20)
        & (green * 100 >= red * 106)
        & (green * 100 >= blue * 106)
    )
    bright_green = strict_green & (green >= 80)
    result = {
        "strict_green_fraction": float(strict_green.mean()),
        "bright_green_fraction": float(bright_green.mean()),
        "mean_luma": float(
            (0.2126 * red + 0.7152 * green + 0.0722 * blue).mean()
        ),
    }
    result.update(component_summary(bright_green))
    return result


def endpoint_records(source: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        ("input_first", source["input_frames"][0]),
        ("input_last", source["input_frames"][-1]),
        ("target_first", source["target_frames"][0]),
        ("target_last", source["target_frames"][-1]),
    ]


def exact_payload(client: Any, frame: dict[str, Any]) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, 6):
        response = None
        try:
            response = client.get_object(
                Bucket=BUCKET,
                Key=KEY_PREFIX + frame["relative_key"],
                VersionId=frame["version_id"],
            )
            payload = response["Body"].read()
            if response.get("VersionId") != frame["version_id"]:
                raise ValueError(f"VersionId drift: {frame['relative_key']}")
            if len(payload) != frame["bytes"] or sha256_bytes(payload) != frame["sha256"]:
                raise ValueError(f"payload identity drift: {frame['relative_key']}")
            return payload
        except (ConnectionClosedError, ReadTimeoutError, TimeoutError, OSError) as error:
            last_error = error
            if attempt == 5:
                break
            time.sleep(0.5 * attempt)
        finally:
            if response is not None:
                response["Body"].close()
    raise RuntimeError(
        f"failed to read exact payload after retries: {frame['relative_key']}"
    ) from last_error


def main() -> int:
    import boto3

    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame_root = args.output / "frames"
    frame_root.mkdir(exist_ok=True)
    inventory = json.loads(args.inventory.read_text())
    if len(inventory.get("sources", [])) != 1000:
        raise ValueError("visible-Input audit requires exactly 1,000 inventory sources")
    client = boto3.client("s3")
    carry_forward_path = args.output / "carry-forward.json"
    carried_thumbnails: set[str] = set()
    if carry_forward_path.is_file():
        carry_forward = json.loads(carry_forward_path.read_text())
        if carry_forward.get("status") != "PASS":
            raise ValueError("endpoint carry-forward report is not PASS")
        carried_thumbnails = {row["thumbnail"] for row in carry_forward["rows"]}

    jobs = []
    for source in inventory["sources"]:
        for role, frame in endpoint_records(source):
            jobs.append((source, role, frame))

    def audit(job: tuple[dict[str, Any], str, dict[str, Any]]) -> dict[str, Any]:
        source, role, frame = job
        destination = frame_root / f"{source['index']:09d}-{role}.jpg"
        if destination.exists():
            with Image.open(destination) as opened:
                image = opened.convert("RGB")
            relative_destination = str(destination.relative_to(args.output))
            acquisition = (
                "trusted_content_equivalent_carry_forward"
                if relative_destination in carried_thumbnails
                else "resumed_verified_thumbnail"
            )
        else:
            payload = exact_payload(client, frame)
            image = render_image(payload, source["crop_box"])
            image.save(destination, format="JPEG", quality=90, optimize=True)
            acquisition = "exact_version_download"
        return {
            "index": source["index"],
            "source_id": source["source_id"],
            "release_id": source["release_id"],
            "crop": source["crop"],
            "semantic_profile": source["semantic_profile"],
            "role": role,
            "frame": {
                key: frame[key]
                for key in ("relative_key", "version_id", "bytes", "sha256")
            },
            "thumbnail": str(destination.relative_to(args.output)),
            "acquisition": acquisition,
            "metrics": image_metrics(image),
        }

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(audit, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if completed % 100 == 0:
                print(f"audited={completed}/{len(futures)}", flush=True)
    rows.sort(key=lambda row: (row["index"], ROLES.index(row["role"])))
    payload = {
        "schema": "task37-visible-endpoint-audit/1",
        "status": "MEASURED_NOT_CLASSIFIED",
        "sample_count": len(inventory["sources"]),
        "endpoint_count": len(rows),
        "source_inventory_sha256": sha256_bytes(args.inventory.read_bytes()),
        "rows": rows,
    }
    report = args.output / "endpoint-audit.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "report": str(report), "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
