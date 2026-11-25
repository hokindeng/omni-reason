from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from src.pipeline.config import (
    NATIVE_FPS,
    PIPELINE_VERSION,
    PROMPT,
    RAW_SHA256,
    RAW_URI,
    RAW_VERSION_ID,
    TASK_ID,
    TASK_NAME,
)

SOURCE_DATASET = "KAIST_Multispectral_CVPR15"
SOURCE_TASK = "Task_36"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _top_level_mp4_atoms(path: Path) -> list[str]:
    atoms: list[str] = []
    with path.open("rb") as handle:
        while True:
            header = handle.read(8)
            if not header:
                break
            if len(header) != 8:
                raise ValueError(f"truncated MP4 atom header: {path}")
            size = int.from_bytes(header[:4], "big")
            atom = header[4:8].decode("ascii", errors="replace")
            header_size = 8
            if size == 1:
                extended = handle.read(8)
                if len(extended) != 8:
                    raise ValueError(f"truncated extended MP4 atom: {path}")
                size = int.from_bytes(extended, "big")
                header_size = 16
            elif size == 0:
                atoms.append(atom)
                break
            if size < header_size:
                raise ValueError(f"invalid MP4 atom size for {atom}: {path}")
            atoms.append(atom)
            handle.seek(size - header_size, 1)
    return atoms


def probe_browser_mp4(
    path: Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_fps: int,
    expected_frames: int,
) -> dict[str, object]:
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RuntimeError("ffmpeg and ffprobe are required for browser-compatible MP4 packaging")
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,codec_tag_string,pix_fmt,width,height,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    expected = {
        "codec_name": "h264",
        "codec_tag_string": "avc1",
        "pix_fmt": "yuv420p",
        "width": expected_width,
        "height": expected_height,
        "nb_frames": str(expected_frames),
    }
    for field, value in expected.items():
        if stream.get(field) != value:
            raise ValueError(
                f"browser codec contract failed for {path}: {field}={stream.get(field)!r}, "
                f"expected {value!r}"
            )
    if Fraction(stream.get("avg_frame_rate", "0/1")) != expected_fps:
        raise ValueError(f"frame-rate drift in browser MP4: {path}")
    atoms = _top_level_mp4_atoms(path)
    if not atoms or atoms[0] != "ftyp" or "moov" not in atoms or "mdat" not in atoms:
        raise ValueError(f"missing required ISO BMFF headers: {path}")
    if atoms.index("moov") > atoms.index("mdat"):
        raise ValueError(f"MP4 is not faststart/moov-first: {path}")
    subprocess.run(
        [ffmpeg, "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        check=True,
        capture_output=True,
    )
    return {"atoms": atoms, **stream}


def transcode_browser_mp4(
    source: Path,
    destination: Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_fps: int,
    expected_frames: int,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg with libx264 is required")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.stem}.", suffix=".mp4", dir=destination.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-tag:v",
                "avc1",
                "-movflags",
                "+faststart",
                "-threads",
                "1",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-y",
                str(temporary),
            ],
            check=True,
            capture_output=True,
        )
        probe_browser_mp4(
            temporary,
            expected_width=expected_width,
            expected_height=expected_height,
            expected_fps=expected_fps,
            expected_frames=expected_frames,
        )
        if destination.exists():
            if sha256(destination) != sha256(temporary):
                raise ValueError(f"refusing to overwrite different media: {destination}")
        else:
            temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def discover(source_root: Path) -> list[tuple[Path, dict[str, object]]]:
    rows: list[tuple[Path, dict[str, object]]] = []
    for metadata_path in sorted(source_root.glob("*/metadata.json")):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("source", {}).get("dataset") != SOURCE_DATASET:
            continue
        source, media, optional = (
            metadata["source"],
            metadata["media"],
            metadata["optional"],
        )
        if metadata["task"]["id"] != SOURCE_TASK or source["uri"] != RAW_URI:
            raise ValueError(f"source identity drift in {metadata_path}")
        if (
            optional["source_archive_version_id"] != RAW_VERSION_ID
            or optional["source_archive_sha256"] != RAW_SHA256
        ):
            raise ValueError(f"Raw identity drift in {metadata_path}")
        if optional["native_fps"] != NATIVE_FPS or any(
            media[r]["fps"] != float(NATIVE_FPS) for r in ("input", "target")
        ):
            raise ValueError(f"cadence drift in {metadata_path}")
        rows.append((metadata_path.parent, metadata))
    rows.sort(key=lambda row: row[1]["source"]["sample_id"])
    if not rows:
        raise ValueError("no KAIST Task36 samples found")
    ids = [row[1]["source"]["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source sample IDs")
    return rows


def select_gate_b(
    rows: list[tuple[Path, dict[str, object]]],
) -> list[tuple[Path, dict[str, object]]]:
    selected: list[tuple[Path, dict[str, object]]] = []
    for split in ("train", "test"):
        for lighting in ("day", "night"):
            candidates = [
                row
                for row in rows
                if row[1]["source"]["split"] == split
                and row[1]["optional"]["lighting"] == lighting
                and row[1]["media"]["input"]["num_frames"] == 60
                and row[1]["media"]["target"]["num_frames"] == 60
            ]
            if len(candidates) < 2:
                raise ValueError(f"insufficient coverage for {split}/{lighting}")
            first = candidates[0]
            first_sequence = first[1]["source"]["sample_id"].split(":", 1)[0]
            last = next(
                row
                for row in reversed(candidates)
                if row[1]["source"]["sample_id"].split(":", 1)[0] != first_sequence
            )
            selected.extend((first, last))
    return selected


def build_metadata(
    source: dict[str, object], sample_id: str, producing_commit: str
) -> dict[str, object]:
    media, optional = source["media"], source["optional"]
    value: dict[str, object] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": source["source"]["split"],
            "sample_id": source["source"]["sample_id"],
            "uri": RAW_URI,
        },
        "media": {
            "input": {**media["target"], "file": "input_video.mp4"},
            "target": {**media["input"], "file": "target_video.mp4"},
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": producing_commit,
        },
        "optional": {
            "split": source["source"]["split"],
            "lighting": optional["lighting"],
            "native_fps": NATIVE_FPS,
            "temporal_sampling": optional["temporal_sampling"],
            "source_archive_version_id": RAW_VERSION_ID,
            "source_archive_sha256": RAW_SHA256,
            "source_index_sha256": optional["source_index_sha256"],
            "thermal_first_member": optional["first_target_member"],
            "thermal_last_member": optional["last_target_member"],
            "visible_first_member": optional["first_input_member"],
            "visible_last_member": optional["last_input_member"],
            "derived_cache": {
                "source_task": SOURCE_TASK,
                "source_sample_id": source["sample_id"],
                "operation": (
                    "role reversal with browser-compatible H.264/avc1 yuv420p faststart "
                    "packaging; source frames and native 20 Hz timing preserved"
                ),
            },
        },
    }
    value["identity"] = {
        "sample_fingerprint": canonical_sha256(
            {
                "task": value["task"],
                "source": value["source"],
                "optional": value["optional"],
            }
        )
    }
    return value


def write_exact(path: Path, payload: bytes) -> None:
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"refusing to overwrite different bytes: {path}")
    if not path.exists():
        path.write_bytes(payload)


def materialize(
    rows: list[tuple[Path, dict[str, object]]], output_root: Path, producing_commit: str
) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for ordinal, (source_dir, source) in enumerate(rows):
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        sample_dir = output_root / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        for filename, original in {
            "input_video.mp4": source_dir / "target_video.mp4",
            "target_video.mp4": source_dir / "input_video.mp4",
        }.items():
            destination = sample_dir / filename
            if not original.is_file():
                raise ValueError(f"missing source media: {original}")
            source_media = source["media"]["target" if filename.startswith("input") else "input"]
            transcode_browser_mp4(
                original,
                destination,
                expected_width=int(source_media["width"]),
                expected_height=int(source_media["height"]),
                expected_fps=NATIVE_FPS,
                expected_frames=int(source_media["num_frames"]),
            )
        metadata = build_metadata(source, sample_id, producing_commit)
        write_exact(sample_dir / "prompt.txt", (PROMPT + "\n").encode())
        write_exact(
            sample_dir / "metadata.json",
            (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode(),
        )
        files = {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(sample_dir.iterdir())
            if p.is_file()
        }
        audit_rows.append(
            {
                "sample_id": sample_id,
                "source_sample_id": source["source"]["sample_id"],
                "source_task_sample_id": source["sample_id"],
                "split": source["source"]["split"],
                "lighting": source["optional"]["lighting"],
                "files": files,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            }
        )
    return {
        "schema_version": "task425-generation-audit/1",
        "source_task": SOURCE_TASK,
        "source_raw_uri": RAW_URI,
        "source_raw_version_id": RAW_VERSION_ID,
        "source_raw_sha256": RAW_SHA256,
        "native_fps": NATIVE_FPS,
        "sample_count": len(audit_rows),
        "samples": audit_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--stage", choices=("gate-b", "full"), required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    rows = discover(args.source_root)
    audit = materialize(
        select_gate_b(rows) if args.stage == "gate-b" else rows,
        args.output_root,
        args.producing_commit,
    )
    audit.update(
        {
            "stage": args.stage,
            "expected_full_units": {
                "count": len(rows),
                "derivation": "all KAIST windows in the verified exhaustive Task36 cache derived from the exact versioned publisher archive; no demonstration or balancing cap",
            },
        }
    )
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
