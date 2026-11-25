"""WiTA full-recording transcription adapter; no character timing is inferred."""

from __future__ import annotations
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from functools import lru_cache
import boto3
import imageio_ffmpeg
import numpy as np
import requests
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from . import config as C

FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def checked_file(path, digest, url=None, s3_key=None):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        if tmp.exists():
            raise ValueError("Unvalidated partial download exists")
        if url:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with tmp.open("xb") as f:
                    for b in r.iter_content(1024 * 1024):
                        f.write(b)
        else:
            boto3.client("s3").download_file("__OMNI_TV2V_BUCKET__", s3_key, str(tmp))
        if sha(tmp) != digest:
            raise ValueError("Downloaded source digest mismatch")
        tmp.rename(path)
    if sha(path) != digest:
        raise ValueError("Cached source digest mismatch: " + path.name)
    return path


def candidates(cache):
    p = checked_file(
        Path(cache) / "frozen_candidates.jsonl",
        C.MANIFEST_SHA,
        s3_key=C.RAW_URI.removeprefix("s3://__OMNI_TV2V_BUCKET__/") + "_FROZEN_CANDIDATES.jsonl",
    )
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 3461:
        raise ValueError("Frozen census changed")
    if [r["candidate_ordinal"] for r in rows] != list(range(3461)):
        raise ValueError("Candidate order changed")
    if len({r["decoded_sequence_sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate source")
    retained = [
        r for r in rows
        if source_index_gap(r) <= C.MAX_SOURCE_INDEX_GAP
        and r["original_frame_count"] <= C.MAX_ORIGINAL_FRAME_COUNT
    ]
    canonical = b"".join(
        (
            json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode()
        for r in retained
    )
    if (
        len(retained) != C.CANDIDATE_COUNT
        or hashlib.sha256(canonical).hexdigest() != C.SELECTED_MANIFEST_SHA
    ):
        raise ValueError("Temporal-density candidate manifest drift")
    return retained


def source_index_gap(row):
    indices = row["selected_frame_ordinals"]
    n = row["original_frame_count"]
    if (
        len(indices) != C.FRAMES
        or any(type(i) is not int for i in indices)
        or indices[0] != 0
        or indices[-1] != n - 1
        or any(b <= a for a, b in zip(indices, indices[1:]))
    ):
        raise ValueError("Invalid complete-recording temporal selection")
    return max(b - a for a, b in zip(indices, indices[1:]))


def select(rows, cohort, limit):
    if limit is not None and limit < 1:
        raise ValueError("--num-samples must be positive")
    if cohort == "gate-b":
        chosen = {}
        # Four risks in each of five categories; deduplicate by original ordinal.
        for cat in sorted({r["category"] for r in rows}):
            pool = [r for r in rows if r["category"] == cat]
            keys = [
                lambda x: (x["original_frame_count"], x["candidate_ordinal"]),
                lambda x: (-x["original_frame_count"], x["candidate_ordinal"]),
                lambda x: (len(x["label"]), x["candidate_ordinal"]),
                lambda x: (-len(x["label"]), x["candidate_ordinal"]),
            ]
            for key in keys:
                r = min(pool, key=key)
                chosen[r["candidate_ordinal"]] = r
        rows = [chosen[i] for i in sorted(chosen)]
    return rows if limit is None else rows[:limit]


@lru_cache(maxsize=4)
def font_cmap(font_path):
    obj = TTFont(str(font_path))
    cmap = obj.getBestCmap()
    obj.close()
    return cmap


def overlay_layout(text, font_path):
    if not text or text.strip() != text or any(ord(c) < 32 for c in text):
        raise ValueError("Invalid transcription")
    if any(ord(c) not in font_cmap(str(font_path)) for c in text if not c.isspace()):
        raise ValueError("Missing transcription glyph")
    # Same rules for every script. Preserve all codepoints; wrap at measured width.
    for size in (20, 18, 16, 14):
        font = ImageFont.truetype(str(font_path), size)
        layer = Image.new("RGBA", (224, 224), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        lines, current = [], ""
        for c in text:
            if draw.textlength(current + c, font=font) > 204 and current:
                lines.append(current)
                current = c
            else:
                current += c
        lines.append(current)
        if len(lines) * (size + 6) > 78:
            continue
        for n, line in enumerate(lines):
            draw.text(
                (112, 8 + n * (size + 6)),
                line,
                font=font,
                fill="white",
                stroke_width=1,
                stroke_fill="black",
                anchor="mt",
            )
        box = layer.getbbox()
        if box and box[0] >= 4 and box[2] <= 220 and box[1] >= 4 and box[3] <= 88:
            return layer, {"font_size": size, "lines": lines, "bbox": list(box)}
    raise ValueError("Transcription exceeds overlay layout")


def overlay(frames, layer):
    return [
        np.asarray(
            Image.alpha_composite(Image.fromarray(f).convert("RGBA"), layer).convert(
                "RGB"
            )
        )
        for f in frames
    ]


def source_frames(row, archive):
    if source_index_gap(row) > C.MAX_SOURCE_INDEX_GAP:
        raise ValueError("Source exceeds temporal quality gate")
    if row["original_frame_count"] > C.MAX_ORIGINAL_FRAME_COUNT:
        raise ValueError("Source exceeds temporal-density gate")
    with zipfile.ZipFile(archive) as z:
        gt = z.read(row["gt_path"])
        if hashlib.sha256(gt).hexdigest() != row["gt_sha256"]:
            raise ValueError("GT digest drift")
        labels = gt.decode(row["gt_encoding"]).splitlines()
        if labels[int(row["source_sequence_id"])] != row["label"]:
            raise ValueError("Sequence/GT mapping mismatch")
        prefix = row["sequence_path"] + "/"
        names = [
            x
            for x in z.namelist()
            if x.startswith(prefix) and re.fullmatch(r"rgb_\d+\.png", x[len(prefix) :])
        ]
        names.sort(key=lambda x: int(re.search(r"(\d+)\.png$", x).group(1)))
        numbers = [int(re.search(r"(\d+)\.png$", x).group(1)) for x in names]
        if len(names) != row["original_frame_count"] or numbers != list(
            range(numbers[0], numbers[0] + len(names))
        ):
            raise ValueError("Frame census/continuity mismatch")
        indices = row["selected_frame_ordinals"]
        if (
            len(indices) != 81
            or len(set(indices)) != 81
            or indices[0] != 0
            or indices[-1] != len(names) - 1
        ):
            raise ValueError("Whole-recording selection failed")
        frames = []
        for i in indices:
            with Image.open(io.BytesIO(z.read(names[i]))) as im:
                im.load()
                if im.size != (224, 224):
                    raise ValueError("Unexpected source dimensions")
                frames.append(np.asarray(im.convert("RGB")))
        return frames


def encode(path, frames, size):
    # Lossless RGB VP9 preserves original PNG pixels exactly after decoding.
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size,
        fps=C.FPS,
        codec="libvpx-vp9",
        pix_fmt_in="rgb24",
        pix_fmt_out="gbrp",
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=[
            "-lossless",
            "1",
            "-deadline",
            "good",
            "-cpu-used",
            "4",
            "-threads",
            "1",
            "-row-mt",
            "0",
            "-lag-in-frames",
            "0",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()


def decode(path):
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24", bits_per_pixel=24)
    meta = next(reader)
    w, h = meta["size"]
    frames = [np.frombuffer(b, np.uint8).reshape(h, w, 3) for b in reader]
    return meta, frames


def metadata(row, commit):
    sid = f"{C.TASK_ID}_{C.TASK_NAME}_{row['candidate_ordinal'] + 1:09d}"
    m = {
        "schema_version": "1.2",
        "sample_id": sid,
        "task": {"id": C.TASK_ID, "name": C.TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "WiTA",
            "split": "unspecified",
            "sample_id": row["sequence_path"],
            "uri": C.RAW_URI + row["raw_archive_relative_key"],
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": 224,
                "height": 224,
                "fps": 15.0,
                "num_frames": 81,
            },
            "target": {
                "file": "target_video.mp4",
                "width": 224,
                "height": 224,
                "fps": 15.0,
                "num_frames": 81,
            },
        },
        "pipeline": {"name": C.TASK_NAME, "version": C.VERSION, "commit": commit},
        "optional": {
            "transcription": row["label"],
            "writer": row["writer"],
            "category": row["category"],
            "original_frame_count": row["original_frame_count"],
            "frame_ordinals": row["selected_frame_ordinals"],
            "original_frame_numbers": row["selected_original_frame_numbers"],
            "archive_sha256": row["archive_sha256"],
            "gt_sha256": row["gt_sha256"],
            "decoded_sequence_sha256": row["decoded_sequence_sha256"],
            "max_source_index_gap": source_index_gap(row),
            "temporal_quality_rule": "max_source_index_gap <= 2",
        },
        "identity": {},
    }
    m["identity"]["sample_fingerprint"] = compute_sample_fingerprint(m)
    validate_metadata(m, sample_id=sid, expected_commit=commit, require_1_2=True)
    return m


def audit_sample(path, expected, original_frames=None, target=None, mask=None):
    if sorted(x.name for x in path.iterdir()) != sorted(FILES):
        raise ValueError("Four-file violation")
    got = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if got != expected:
        raise ValueError("Metadata/identity drift")
    validate_metadata(
        got,
        sample_id=path.name,
        expected_commit=expected["pipeline"]["commit"],
        require_1_2=True,
    )
    if (path / "prompt.txt").read_bytes() != (C.PROMPT + "\n").encode():
        raise ValueError("Prompt drift")
    metrics, decoded = {}, {}
    for role in ["input", "target"]:
        info, frames = decode(path / (role + "_video.mp4"))
        if (
            len(frames) != 81
            or tuple(info["size"]) != (224, 224)
            or abs(info["fps"] - C.FPS) > 0.00001
            or abs(info["duration"] - 81 / C.FPS) > 0.001
        ):
            raise ValueError("Media metadata/timeline mismatch")
        decoded[role] = frames
    if original_frames is not None:
        if not all(
            np.array_equal(a, b) for a, b in zip(decoded["input"], original_frames)
        ):
            raise ValueError("Input must reproduce every selected PNG pixel exactly")
        metrics["input_source_pixel_exact"] = True
    if target is not None:
        if not all(np.array_equal(a, b) for a, b in zip(decoded["target"], target)):
            raise ValueError("Target must reproduce overlay composition exactly")
        metrics["target_composition_pixel_exact"] = True
    if mask is not None:
        if not all(
            np.array_equal(a[~mask], b[~mask])
            for a, b in zip(decoded["input"], decoded["target"])
        ):
            raise ValueError("Non-overlay pixels changed")
        if not all(
            np.any(a[mask] != b[mask])
            for a, b in zip(decoded["input"], decoded["target"])
        ):
            raise ValueError("Missing overlay in a frame")
        metrics["outside_overlay_pixel_exact_all_81"] = True
        metrics["overlay_present_all_81"] = True
    if len({hashlib.sha256(x.tobytes()).hexdigest() for x in decoded["input"]}) < 2:
        raise ValueError("Frozen input")
    return {
        "files": {
            n: {"bytes": (path / n).stat().st_size, "sha256": sha(path / n)}
            for n in FILES
        },
        "metrics": metrics,
    }


def run(args):
    root = Path(__file__).resolve().parents[2]
    commit = resolve_clean_commit(root)
    rows = select(candidates(args.cache), args.cohort, args.num_samples)
    output = Path(args.output).resolve()
    if output == root or root in output.parents:
        raise ValueError("Output must be outside code tree")
    output.mkdir(parents=True, exist_ok=True)
    receipts = output / "_receipts"
    receipts.mkdir(exist_ok=True)
    font = checked_file(
        Path(args.cache) / "NotoSansCJKkr-Regular.otf", C.FONT_SHA, url=C.FONT_URL
    )
    checked_archives = {}
    summary = {
        "commit": commit,
        "cohort": args.cohort,
        "selected": len(rows),
        "created": 0,
        "skipped": 0,
        "samples": [],
    }
    for row in rows:
        m = metadata(row, commit)
        sid = m["sample_id"]
        dest = output / sid
        receipt = receipts / (sid + ".json")
        if dest.exists():
            if not receipt.exists():
                raise ValueError("Existing sample lacks audit receipt")
            current = audit_sample(dest, m)
            old = json.loads(receipt.read_text())
            if current["files"] != old["files"]:
                raise ValueError("Existing payload hash drift")
            summary["skipped"] += 1
            summary["samples"].append({"sample_id": sid, **old})
            continue
        if row["archive"] not in checked_archives:
            checked_archives[row["archive"]] = checked_file(
                Path(args.cache) / "archives" / row["archive"],
                row["archive_sha256"],
                s3_key=C.RAW_URI.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
                + row["raw_archive_relative_key"],
            )
        frames = source_frames(row, checked_archives[row["archive"]])
        layer, layout = overlay_layout(row["label"], font)
        target = overlay(frames, layer)
        mask = np.asarray(layer)[:, :, 3] > 0
        tmp = output / (".partial-" + sid)
        tmp.mkdir()
        encode(tmp / "input_video.mp4", frames, (224, 224))
        encode(tmp / "target_video.mp4", target, (224, 224))
        (tmp / "prompt.txt").write_text(C.PROMPT + "\n", encoding="utf-8")
        write_json(tmp / "metadata.json", m)
        # Audit under canonical sample name only after atomic no-overwrite rename.
        if dest.exists():
            raise ValueError("Output collision")
        tmp.rename(dest)
        result = audit_sample(dest, m, frames, target, mask)
        with receipt.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        summary["created"] += 1
        summary["samples"].append({"sample_id": sid, **result})
        print(
            json.dumps({"sample": sid, "status": "PASS"}, ensure_ascii=False),
            flush=True,
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
