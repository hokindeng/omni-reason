#!/usr/bin/env python3
"""Build bounded multi-view RGB sheets for Agent-owned Task 328 supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont


MISSING_STATE_CHUNK = "taco/taco_pour_in_some__box__plate_20231027_166/chunk_00"
MISSING_STATE_ORDINAL_START = 67_900
NUM_FRAMES = 80


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode(path: Path, wanted: list[int]) -> dict[int, Image.Image]:
    required = set(wanted)
    decoded: dict[int, Image.Image] = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in required:
                decoded[index] = frame.to_image().convert("RGB")
                if len(decoded) == len(required):
                    break
    missing = sorted(required - set(decoded))
    if missing:
        raise ValueError(f"missing video frames {missing} in {path}")
    return decoded


def _video(source_root: Path, chunk: str, camera: str) -> Path:
    return source_root / chunk / f"lerobot/videos/observation.images.{camera}/chunk-000/file-000.mp4"


def _pair(ego: Image.Image, auxiliary: Image.Image, label: str) -> Image.Image:
    image = Image.new("RGB", (1024, 548), "white")
    image.paste(ego, (0, 36))
    image.paste(auxiliary, (512, 36))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    draw.text((8, 8), f"{label} | EGO", fill="black", font=font)
    draw.text((520, 8), f"{label} | AUX", fill="black", font=font)
    return image


def _sheet(pairs: list[Image.Image], labels: list[str]) -> Image.Image:
    thumb_w, thumb_h = 512, 274
    columns = 2
    rows = (len(pairs) + columns - 1) // columns
    output = Image.new("RGB", (columns * thumb_w, rows * thumb_h), "white")
    for index, (pair, label) in enumerate(zip(pairs, labels, strict=True)):
        thumb = pair.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = (index % columns) * thumb_w
        y = (index // columns) * thumb_h
        output.paste(thumb, (x, y))
    return output


def _overview(records: list[dict[str, object]], output_dir: Path) -> dict[str, object]:
    thumb_w = 384
    header_h = 28
    columns = 4
    thumbnails: list[Image.Image] = []
    for record in records:
        source = Image.open(output_dir / record["sheet"]["path"]).convert("RGB")
        thumb_h = round(source.height * thumb_w / source.width)
        thumb = source.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (thumb_w, header_h + thumb_h), "white")
        cell.paste(thumb, (0, header_h))
        draw = ImageDraw.Draw(cell)
        draw.text(
            (6, 6),
            f"{record['sample_id']} | ordinal {record['candidate_ordinal']}",
            fill="black",
            font=ImageFont.load_default(size=16),
        )
        thumbnails.append(cell)
    cell_h = max(image.height for image in thumbnails)
    rows = (len(thumbnails) + columns - 1) // columns
    overview = Image.new("RGB", (columns * thumb_w, rows * cell_h), "white")
    for index, thumb in enumerate(thumbnails):
        overview.paste(thumb, ((index % columns) * thumb_w, (index // columns) * cell_h))
    path = output_dir / "overview.jpg"
    overview.save(path, quality=78, subsampling=2)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _write_sample(
    *,
    source_root: Path,
    output_dir: Path,
    sample_id: str,
    candidate_ordinal: int,
    source_chunk: str,
    episode_index: int,
    episode_start: int,
    window_start: int,
    reference_camera: str,
    relative_frames: list[int],
    objects: list[str],
    decoded: dict[Path, dict[int, Image.Image]],
) -> dict[str, object]:
    absolute = [episode_start + window_start + frame for frame in relative_frames]
    ego = decoded[_video(source_root, source_chunk, "ego_cam")]
    auxiliary = decoded[_video(source_root, source_chunk, reference_camera)]
    destination = output_dir / sample_id
    destination.mkdir(parents=True, exist_ok=False)
    pairs: list[Image.Image] = []
    labels: list[str] = []
    frames: list[dict[str, object]] = []
    for relative, source_frame in zip(relative_frames, absolute, strict=True):
        label = f"ordinal {candidate_ordinal:09d} | episode {episode_index:02d} | frame {relative:02d}"
        image = _pair(ego[source_frame], auxiliary[source_frame], label)
        path = destination / f"frame-{relative:02d}.jpg"
        image.save(path, quality=92, subsampling=0)
        pairs.append(image)
        labels.append(label)
        frames.append(
            {
                "relative_frame": relative,
                "source_frame": source_frame,
                "path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    sheet_path = destination / "sheet.jpg"
    _sheet(pairs, labels).save(sheet_path, quality=90, subsampling=0)
    return {
        "sample_id": sample_id,
        "candidate_ordinal": candidate_ordinal,
        "source_chunk": source_chunk,
        "episode_index": episode_index,
        "episode_start_frame": episode_start,
        "window_start_frame": window_start,
        "window_num_frames": NUM_FRAMES,
        "reference_camera": reference_camera,
        "objects": objects,
        "frames": frames,
        "sheet": {
            "path": str(sheet_path.relative_to(output_dir)),
            "bytes": sheet_path.stat().st_size,
            "sha256": _sha256(sheet_path),
        },
    }


def _missing_state_rows(source_root: Path, frames: list[int]) -> list[dict[str, object]]:
    done = json.loads((source_root / MISSING_STATE_CHUNK / "_DONE").read_text(encoding="utf-8"))
    lengths = done["completion_manifest"]["episode_frames"]
    if len(lengths) != 20:
        raise ValueError("missing-state chunk does not declare exactly 20 episodes")
    rows: list[dict[str, object]] = []
    start = 0
    for episode, length in enumerate(lengths):
        if length < NUM_FRAMES:
            raise ValueError(f"episode {episode} is shorter than {NUM_FRAMES}")
        rows.append(
            {
                "sample_id": f"missing-{episode:02d}",
                "candidate_ordinal": MISSING_STATE_ORDINAL_START + episode,
                "source_chunk": MISSING_STATE_CHUNK,
                "episode_index": episode,
                "episode_start": start,
                "window_start": (length - NUM_FRAMES) // 2,
                "reference_camera": f"exo_cam_{episode % 4}",
                "relative_frames": frames,
                "objects": ["Box", "Plate"],
            }
        )
        start += length
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", default="0,10,20,30,40,44,45,50,60,70,79")
    parser.add_argument("--gate-b", action="store_true")
    parser.add_argument("--missing-state", action="store_true")
    args = parser.parse_args()
    if args.gate_b == args.missing_state:
        raise ValueError("select exactly one of --gate-b or --missing-state")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    frames = sorted({int(value) for value in args.frames.split(",")})
    if not frames or frames[0] < 0 or frames[-1] >= NUM_FRAMES:
        raise ValueError("review frames must be inside [0, 80)")

    if args.gate_b:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        rows = [
            {
                "sample_id": f"gate-b-{sample['sample_index']:02d}",
                "candidate_ordinal": sample["candidate_ordinal"],
                "source_chunk": sample["source_chunk"],
                "episode_index": sample["episode_index"],
                "episode_start": sample["episode_source_start_frame"],
                "window_start": sample["window_start_frame"],
                "reference_camera": sample["reference_camera"],
                "relative_frames": sorted(
                    {
                        *frames,
                        *(
                            boundary
                            for span in sample["answer_spans"][:-1]
                            for boundary in (span["stop"] - 1, span["stop"])
                        ),
                    }
                ),
                "objects": sample["objects"],
            }
            for sample in selection["samples"]
        ]
    else:
        rows = _missing_state_rows(args.source_root, frames)

    wanted_by_video: dict[Path, set[int]] = {}
    for row in rows:
        absolute = {
            row["episode_start"] + row["window_start"] + frame
            for frame in row["relative_frames"]
        }
        for camera in ("ego_cam", row["reference_camera"]):
            wanted_by_video.setdefault(
                _video(args.source_root, row["source_chunk"], camera), set()
            ).update(absolute)
    decoded = {
        path: _decode(path, sorted(wanted))
        for path, wanted in sorted(wanted_by_video.items(), key=lambda item: str(item[0]))
    }
    records = [
        _write_sample(
            source_root=args.source_root,
            output_dir=args.output_dir,
            decoded=decoded,
            **row,
        )
        for row in rows
    ]
    overview = _overview(records, args.output_dir)
    manifest = {
        "schema": "task328-agent-visual-review/1",
        "source_revision": "2376c2eb477685ac5da47d3b634fbed31c0ccef5",
        "overview": overview,
        "samples": records,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"samples": len(records), "manifest": str(manifest_path), "sha256": _sha256(manifest_path)}))


if __name__ == "__main__":
    main()
