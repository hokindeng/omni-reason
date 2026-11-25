#!/usr/bin/env python3
"""Build Agent-facing representative RGB review sheets for Task 328 Full.

This helper deliberately keeps contact metadata advisory: it selects an
information-rich 80-frame window and prints contact counts, but it never emits
grasp labels.  Those labels are supplied only after the representative RGB
sheet has been visually reviewed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq


SOURCE_REVISION = "2376c2eb477685ac5da47d3b634fbed31c0ccef5"
SOURCE_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_328_robot_object_contact_slip_correction_data-pipeline/upstream/"
    f"{SOURCE_REVISION}/"
)
CAMERAS = (
    "ego_cam",
    "front_cam",
    "exo_cam_0",
    "exo_cam_1",
    "exo_cam_2",
    "exo_cam_3",
)
VIDEO_PATTERN = re.compile(
    r"^(taco/[^/]+/chunk_[0-9]+)/lerobot/videos/"
    r"observation\.images\.([^/]+)/chunk-000/file-000\.mp4$"
)
SEQUENCE_PATTERN = re.compile(
    r"^taco_(brush|cut|dust|empty|hit|measure|pour_in_some)__"
    r"([^_]+)__([^_]+)_[0-9]{8}_[0-9]+$"
)
FRAME_OFFSETS = (0, 11, 22, 34, 45, 56, 68, 79)


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def command(arguments: list[str], *, timeout: int = 600) -> bytes:
    return subprocess.run(arguments, check=True, capture_output=True, timeout=timeout).stdout


def inventory_census(path: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    roles: dict[str, set[str]] = defaultdict(set)
    identities: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            match = VIDEO_PATTERN.match(row["path"])
            if not match or match.group(2) not in CAMERAS:
                continue
            chunk, camera = match.groups()
            roles[chunk].add(camera)
            identities[row["path"]] = row
    complete = sorted(chunk for chunk, observed in roles.items() if observed == set(CAMERAS))
    if len(complete) != 3_536:
        raise ValueError(f"complete chunk count differs: {len(complete)}")
    return complete, identities


def parse_sequence(sequence: str) -> tuple[str, str, str]:
    match = SEQUENCE_PATTERN.fullmatch(sequence)
    if not match:
        raise ValueError(f"unexpected sequence name: {sequence}")
    return match.groups()


def contact_counts(values: list[list[int]]) -> list[int]:
    return [sum(isinstance(item, int) and item > 0 for item in frame) for frame in values]


def resample_frames(values: list[list[int]], output_frames: int) -> list[list[int]]:
    """Map the motion timeline to the rendered episode timeline."""
    if not values or output_frames <= 0:
        raise ValueError("cannot resample an empty trajectory")
    return [
        values[min(len(values) - 1, (index * len(values)) // output_frames)]
        for index in range(output_frames)
    ]


def dominant_part_ids(values: list[list[int]], start: int) -> dict[str, int]:
    result: dict[str, int] = {}
    for offset in FRAME_OFFSETS:
        ids = [item for item in values[start + offset] if isinstance(item, int) and item > 0]
        result[str(offset)] = Counter(ids).most_common(1)[0][0] if ids else 0
    return result


def best_window(left: list[int], right: list[int], limit: int, *, has_contact: bool) -> int:
    if limit < 80 or len(left) < 80 or len(right) < 80:
        raise ValueError("trajectory cannot supply an 80-frame window")
    last = min(limit, len(left), len(right)) - 80
    if not has_contact:
        return last // 2
    candidates: list[tuple[tuple[float, ...], int]] = []
    for start in range(last + 1):
        lc = left[start : start + 80]
        rc = right[start : start + 80]
        # Favor windows that expose both interactions, then total evidence and
        # temporal stability.  This chooses what the Agent should inspect; it
        # does not decide whether the visible configuration is a grasp.
        both = sum(min(a, 4) + min(b, 4) for a, b in zip(lc, rc))
        occupied = sum(a > 0 for a in lc) + sum(b > 0 for b in rc)
        changes = sum((lc[i] > 0) != (lc[i - 1] > 0) for i in range(1, 80))
        changes += sum((rc[i] > 0) != (rc[i - 1] > 0) for i in range(1, 80))
        center_bias = -abs((start + 39.5) - (limit - 1) / 2)
        candidates.append(((occupied, both, -changes, center_bias), start))
    return max(candidates)[1]


def episode_facts(done_root: Path, chunks: list[str]) -> tuple[int, dict[str, list[int]]]:
    facts: dict[str, list[int]] = {}
    for chunk in chunks:
        payload = json.loads((done_root / chunk / "_DONE").read_text(encoding="utf-8"))
        frames = payload["completion_manifest"]["episode_frames"]
        cameras = payload["completion_manifest"]["camera_names"]
        contract = payload["generation_contract"]
        if (
            len(frames) != 20
            or not set(CAMERAS).issubset(cameras)
            or contract["traj_index"] != "0"
            or contract["seq"] != chunk.split("/")[1]
        ):
            raise ValueError(f"completion contract differs: {chunk}")
        facts[chunk] = frames
    return min(min(rows) for rows in facts.values()), facts


def frames(path: Path, indices: list[int]) -> list[Image.Image]:
    expression = "+".join(f"eq(n\\,{index})" for index in indices)
    payload = command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-vf",
            f"select={expression},scale=192:192",
            "-vsync",
            "0",
            "-frames:v",
            str(len(indices)),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=180,
    )
    frame_bytes = 192 * 192 * 3
    if len(payload) != len(indices) * frame_bytes:
        raise ValueError(f"frame decode differs: {path}: {indices}")
    return [
        Image.frombytes("RGB", (192, 192), payload[index * frame_bytes : (index + 1) * frame_bytes])
        for index in range(len(indices))
    ]


def font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def build_sheet(record: dict[str, Any], *, temp_root: Path, output_root: Path) -> None:
    sequence = record["sequence"]
    chunk = record["representative_chunk"]
    work = Path(tempfile.mkdtemp(prefix=f"{record['sequence_index']:04d}-", dir=temp_root))
    try:
        videos: dict[str, Path] = {}
        for camera in ("ego_cam", "exo_cam_0"):
            relative = (
                f"{chunk}/lerobot/videos/observation.images.{camera}/"
                "chunk-000/file-000.mp4"
            )
            local = work / f"{camera}.mp4"
            command(["aws", "s3", "cp", "--only-show-errors", SOURCE_PREFIX + relative, str(local)], timeout=900)
            identity = record["representative_assets"][camera]
            if local.stat().st_size != identity["bytes"]:
                raise ValueError(f"downloaded source size differs: {relative}")
            digest = hashlib.sha256(local.read_bytes()).hexdigest()
            if digest != identity["sha256"]:
                raise ValueError(f"downloaded source digest differs: {relative}")
            videos[camera] = local
        start = record["window_start_frame"]
        canvas = Image.new("RGB", (1536, 438), (18, 22, 29))
        draw = ImageDraw.Draw(canvas)
        title = (
            f"#{record['sequence_index']:03d}  {sequence}  window={start}:{start + 80}  "
            f"objects={record['objects'][0]} | {record['objects'][1]}"
        )
        draw.text((12, 7), title, fill=(245, 247, 250), font=font(18))
        draw.text(
            (12, 30),
            "top: ego_cam   bottom: exo_cam_0   advisory contact count / dominant part ID",
            fill=(178, 188, 202),
            font=font(14),
        )
        indices = [start + offset for offset in FRAME_OFFSETS]
        decoded = {camera: frames(path, indices) for camera, path in videos.items()}
        for column, offset in enumerate(FRAME_OFFSETS):
            x = column * 192
            canvas.paste(decoded["ego_cam"][column], (x, 54))
            canvas.paste(decoded["exo_cam_0"][column], (x, 246))
            left = record["advisory_contact"]["left"]
            right = record["advisory_contact"]["right"]
            label = (
                f"+{offset:02d}  L{left['counts'][str(offset)]}/p{left['parts'][str(offset)]} "
                f"R{right['counts'][str(offset)]}/p{right['parts'][str(offset)]}"
            )
            draw.rectangle((x, 224, x + 191, 246), fill=(0, 0, 0))
            draw.text((x + 4, 227), label, fill=(255, 211, 92), font=font(13))
        canvas.save(output_root / f"sequence-{record['sequence_index']:04d}.jpg", quality=88, optimize=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_pages(records: list[dict[str, Any]], sheets: Path, pages: Path) -> None:
    pages.mkdir(parents=True, exist_ok=True)
    for page_index, begin in enumerate(range(0, len(records), 6)):
        group = records[begin : begin + 6]
        page = Image.new("RGB", (1536, 438 * len(group)), (10, 12, 16))
        for row, record in enumerate(group):
            with Image.open(sheets / f"sequence-{record['sequence_index']:04d}.jpg") as sheet:
                page.paste(sheet.convert("RGB"), (0, row * 438))
        page.save(pages / f"page-{page_index:03d}.jpg", quality=90, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--done-root", type=Path, required=True)
    parser.add_argument("--motion-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    complete, identities = inventory_census(args.source_inventory)
    grouped: dict[str, list[str]] = defaultdict(list)
    for chunk in complete:
        grouped[chunk.split("/")[1]].append(chunk)
    if len(grouped) != 711:
        raise ValueError(f"complete sequence count differs: {len(grouped)}")
    records: list[dict[str, Any]] = []
    for sequence_index, sequence in enumerate(sorted(grouped)):
        chunks = grouped[sequence]
        action, first_object, second_object = parse_sequence(sequence)
        limit, chunk_episode_frames = episode_facts(args.done_root, chunks)
        motion_path = args.motion_root / "taco" / sequence / "motion_v1.parquet"
        names = set(pq.read_schema(motion_path).names)
        has_contact = {
            "mano_left_object_contact_part_ids",
            "mano_right_object_contact_part_ids",
        }.issubset(names)
        columns = (
            ["mano_left_object_contact_part_ids", "mano_right_object_contact_part_ids"]
            if has_contact
            else ["robot_left_wrist_position"]
        )
        motion = pq.read_table(motion_path, columns=columns).to_pylist()[0]
        if has_contact:
            left_values = motion["mano_left_object_contact_part_ids"]
            right_values = motion["mano_right_object_contact_part_ids"]
        else:
            frame_count = len(motion["robot_left_wrist_position"])
            left_values = [[0] for _ in range(frame_count)]
            right_values = [[0] for _ in range(frame_count)]
        left_values = resample_frames(left_values, limit)
        right_values = resample_frames(right_values, limit)
        left_counts = contact_counts(left_values)
        right_counts = contact_counts(right_values)
        start = best_window(left_counts, right_counts, limit, has_contact=has_contact)
        representative_chunk = chunks[0]
        assets: dict[str, dict[str, Any]] = {}
        for camera in ("ego_cam", "exo_cam_0"):
            relative = (
                f"{representative_chunk}/lerobot/videos/observation.images.{camera}/"
                "chunk-000/file-000.mp4"
            )
            row = identities[relative]
            if not isinstance(row.get("lfs_oid"), str):
                raise ValueError(f"source video lacks LFS identity: {relative}")
            assets[camera] = {
                "path": relative,
                "bytes": row["size"],
                "sha256": row["lfs_oid"],
            }
        records.append(
            {
                "sequence_index": sequence_index,
                "sequence": sequence,
                "action": action,
                "objects": [first_object.replace("-", " ").title(), second_object.replace("-", " ").title()],
                "eligible_chunks": chunks,
                "chunk_episode_frames": chunk_episode_frames,
                "representative_chunk": representative_chunk,
                "representative_assets": assets,
                "window_start_frame": start,
                "contact_metadata_available": has_contact,
                "advisory_contact": {
                    "left": {
                        "counts": {str(offset): left_counts[start + offset] for offset in FRAME_OFFSETS},
                        "parts": dominant_part_ids(left_values, start),
                    },
                    "right": {
                        "counts": {str(offset): right_counts[start + offset] for offset in FRAME_OFFSETS},
                        "parts": dominant_part_ids(right_values, start),
                    },
                },
            }
        )
    output = {
        "schema": "task328-full-visual-review-census/1",
        "source_revision": SOURCE_REVISION,
        "complete_chunk_count": len(complete),
        "sequence_count": len(records),
        "records": records,
    }
    args.output_root.mkdir(parents=True, exist_ok=False)
    manifest = args.output_root / "review-census.json"
    manifest.write_bytes(canonical_json(output))
    sheets = args.output_root / "sheets"
    pages = args.output_root / "pages"
    temp_root = args.output_root / "tmp"
    sheets.mkdir()
    temp_root.mkdir()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda record: build_sheet(record, temp_root=temp_root, output_root=sheets), records))
    temp_root.rmdir()
    build_pages(records, sheets, pages)
    print(
        json.dumps(
            {
                "status": "PASS",
                "sequences": len(records),
                "chunks": len(complete),
                "pages": len(list(pages.glob("page-*.jpg"))),
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
