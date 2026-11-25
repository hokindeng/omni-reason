"""One deterministic source-to-sample path for Gate B and post-merge Full."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import cv2
import imageio_ffmpeg
import numpy as np

NAME = "mobile_document_video_perspective_rectification"
PROMPT = "Rectify the handheld document video to a stable fronto-parallel view while preserving document content and frame timing."
WIDTH, HEIGHT, FPS = 512, 384, 10.0
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_sources(catalog_path: Path, inventory_path: Path) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if catalog.get("schema_version") != "task558-midv500-source-catalog/1":
        raise ValueError("invalid official source catalog")
    if inventory.get("schema_version") != "task558-midv500-source-inventory/1":
        raise ValueError("invalid full Raw inventory")
    if len(catalog.get("archives", [])) != 50 or len(inventory.get("archives", [])) != 50:
        raise ValueError("MIDV-500 scope requires all 50 document archives")
    if inventory.get("expected_sample_count") != 500 or inventory.get("frames_per_condition") != 30:
        raise ValueError("MIDV-500 scope requires 500 complete 30-frame clips")
    if inventory.get("conditions") != catalog.get("conditions") or len(catalog["conditions"]) != 10:
        raise ValueError("condition list differs from official catalog")
    if len(set(catalog["conditions"])) != 10:
        raise ValueError("duplicate conditions in official catalog")
    if len({item["archive_name"] for item in catalog["archives"]}) != 50:
        raise ValueError("duplicate archive in official catalog")
    for number, (expected, actual) in enumerate(zip(catalog["archives"], inventory["archives"]), 1):
        if any(actual.get(key) != expected[key] for key in ("document_index", "archive_name", "source_url")):
            raise ValueError(f"archive catalog mismatch at document {number}")
        if (actual["document_index"] != number or
                actual.get("s3_uri") != inventory["raw_prefix"] + actual["archive_name"]):
            raise ValueError(f"invalid canonical Raw identity at document {number}")
        if not actual.get("version_id") or not re.fullmatch("[0-9a-f]{64}", actual.get("sha256", "")):
            raise ValueError(f"archive {number} lacks version or checksum")
        if not isinstance(actual.get("bytes"), int) or actual["bytes"] <= 0:
            raise ValueError(f"archive {number} lacks byte count")
    return inventory


def candidates(inventory: dict) -> list[dict]:
    return [
        {"ordinal": (archive["document_index"] - 1) * 10 + position,
         "condition": condition, "archive": archive}
        for archive in inventory["archives"]
        for position, condition in enumerate(inventory["conditions"], 1)
    ]


def select(all_candidates: list[dict], indices: str | None, first_n: int | None) -> list[dict]:
    if indices is not None and first_n is not None:
        raise ValueError("choose --sample-indices or --first-n")
    if indices is not None:
        numbers = sorted(int(part.strip()) for part in indices.split(","))
        if not numbers or len(set(numbers)) != len(numbers) or numbers[0] < 1 or numbers[-1] > 500:
            raise ValueError("sample indices must be unique and within 1..500")
        return [all_candidates[number - 1] for number in numbers]
    if first_n is not None:
        if not 1 <= first_n <= 500:
            raise ValueError("first-N must be within 1..500")
        return all_candidates[:first_n]
    return all_candidates


def archive_path(item: dict, cache_dir: Path, archive_dir: Path | None) -> tuple[Path, bool]:
    name = item["archive_name"]
    if archive_dir is not None and (archive_dir / name).is_file():
        path, temporary = archive_dir / name, False
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path, temporary = cache_dir / name, True
        if not path.exists():
            uri = urlparse(item["s3_uri"])
            subprocess.run(
                ["aws", "s3api", "get-object", "--bucket", uri.netloc, "--key", uri.path.lstrip("/"),
                 "--version-id", item["version_id"], str(path)],
                check=True, capture_output=True, text=True,
            )
    if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
        raise ValueError(f"Raw archive mismatch: {name}")
    return path, temporary


def _letterbox(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height)
    w, h = round(width * scale), round(height * scale)
    resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    result = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x, y = (WIDTH - w) // 2, (HEIGHT - h) // 2
    result[y:y + h, x:x + w] = resized
    return result


def _rectify(frame: np.ndarray, quad: object) -> np.ndarray:
    points = np.asarray(quad, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("invalid quadrilateral")
    if abs(cv2.contourArea(points)) < 100 or not cv2.isContourConvex(points):
        raise ValueError("degenerate quadrilateral")
    # Canonicalize annotation order across document types before warping.
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    if cv2.contourArea(points) < 0:
        points = points[::-1]
    points = np.roll(points, -int(np.argmin(points[:, 0] + points[:, 1])), axis=0)
    target = np.asarray([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]], np.float32)
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(points, target), (WIDTH, HEIGHT))


def sample_id(ordinal: int) -> str:
    return f"Task_558_{NAME}_{ordinal:09d}"


def metadata(candidate: dict, frame_ids: list[str], commit: str) -> dict:
    archive = candidate["archive"]
    record = {
        "schema_version": "1.2", "sample_id": sample_id(candidate["ordinal"]),
        "task": {"id": "Task_558", "name": NAME, "modality": "v2v"},
        "source": {"dataset": "MIDV-500", "split": "official-full-500",
                   "sample_id": f"{archive['archive_name'][:-4]}/{candidate['condition']}",
                   "uri": f"{archive['s3_uri']}?versionId={archive['version_id']}"},
        "media": {role: {"file": f"{role}_video.mp4", "width": WIDTH, "height": HEIGHT,
                         "fps": FPS, "num_frames": len(frame_ids)} for role in ("input", "target")},
        "pipeline": {"name": NAME, "version": "0.2.0", "commit": commit},
        "optional": {"document_index": archive["document_index"], "condition": candidate["condition"],
                     "frame_ids": frame_ids, "raw_sha256": archive["sha256"], "audio": False},
    }
    logical = json.dumps({key: record[key] for key in ("task", "source", "optional")},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    record["identity"] = {"sample_fingerprint": hashlib.sha256(logical.encode()).hexdigest()}
    return record


def _writer(path: Path):
    stream = imageio_ffmpeg.write_frames(str(path), (WIDTH, HEIGHT), fps=FPS,
                                         codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                                         output_params=["-crf", "18", "-movflags", "+faststart"])
    stream.send(None)
    return stream


def frame_pairs(archive: zipfile.ZipFile, candidate: dict) -> tuple[list[str], list[str]]:
    document = candidate["archive"]["archive_name"][:-4]
    condition = candidate["condition"]
    prefix = f"{document}/images/{condition}/"
    names = set(archive.namelist())
    images = sorted(name for name in names if name.startswith(prefix) and name.endswith(".tif"))
    ground = [f"{document}/ground_truth/{condition}/{Path(name).stem}.json" for name in images]
    if len(images) != 30 or any(name not in names for name in ground):
        raise ValueError(f"incomplete image/quad pairing: {document}/{condition}")
    return images, ground


def render(archive: zipfile.ZipFile, candidate: dict, output_root: Path, commit: str) -> Path:
    images, ground = frame_pairs(archive, candidate)
    output = output_root / sample_id(candidate["ordinal"])
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".partial.", dir=output_root))
    try:
        input_writer, target_writer = _writer(staging / "input_video.mp4"), _writer(staging / "target_video.mp4")
        try:
            for image_name, ground_name in zip(images, ground):
                frame = cv2.imdecode(np.frombuffer(archive.read(image_name), np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                    raise ValueError(f"cannot decode RGB frame: {image_name}")
                quad = json.loads(archive.read(ground_name))["quad"]
                input_writer.send(cv2.cvtColor(_letterbox(frame), cv2.COLOR_BGR2RGB).tobytes())
                target_writer.send(cv2.cvtColor(_rectify(frame, quad), cv2.COLOR_BGR2RGB).tobytes())
        finally:
            input_writer.close()
            target_writer.close()
        (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        (staging / "metadata.json").write_text(
            json.dumps(metadata(candidate, [Path(name).stem for name in images], commit), indent=2) + "\n",
            encoding="utf-8",
        )
        if {path.name for path in staging.iterdir()} != FILES:
            raise ValueError("sample does not contain exact four-file payload")
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging)
        raise
    return output


def verify_resume(path: Path, candidate: dict, commit: str, frame_ids: list[str]) -> None:
    if {item.name for item in path.iterdir()} != FILES:
        raise ValueError(f"incomplete existing sample: {path}")
    record = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    expected = metadata(candidate, frame_ids, commit)
    if record != expected or (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"existing sample identity differs: {path}")
    for role in ("input", "target"):
        media_path = path / f"{role}_video.mp4"
        capture = cv2.VideoCapture(str(media_path))
        try:
            if (not capture.isOpened() or
                    int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != 30 or
                    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) != WIDTH or
                    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) != HEIGHT or
                    abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.01):
                raise ValueError(f"existing video invalid: {media_path}")
            for _ in range(30):
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise ValueError(f"existing video does not decode: {media_path}")
        finally:
            capture.release()


def generate(*, catalog: Path, inventory_path: Path, output_root: Path, cache_dir: Path,
             archive_dir: Path | None, commit: str, indices: str | None, first_n: int | None,
             resume: bool) -> dict:
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    inventory = load_sources(catalog, inventory_path)
    chosen = select(candidates(inventory), indices, first_n)
    output_root.mkdir(parents=True, exist_ok=True)
    produced, skipped = [], []
    for document in sorted({item["archive"]["document_index"] for item in chosen}):
        group = [item for item in chosen if item["archive"]["document_index"] == document]
        local, temporary = archive_path(group[0]["archive"], cache_dir, archive_dir)
        try:
            with zipfile.ZipFile(local) as source:
                for item in group:
                    output = output_root / sample_id(item["ordinal"])
                    if output.exists() and resume:
                        images, _ = frame_pairs(source, item)
                        verify_resume(output, item, commit, [Path(name).stem for name in images])
                        skipped.append(output.name)
                    else:
                        render(source, item, output_root, commit)
                        produced.append(output.name)
        finally:
            if temporary:
                local.unlink(missing_ok=True)
    return {"schema_version": "task558-generation-report/1", "candidate_count": 500,
            "source_inventory_sha256": digest(inventory_path), "pipeline_commit": commit,
            "selected_ordinals": [item["ordinal"] for item in chosen],
            "produced_sample_ids": produced, "resumed_sample_ids": skipped,
            "payload_sha256": {
                sample_id: {file: digest(output_root / sample_id / file) for file in sorted(FILES)}
                for sample_id in produced + skipped
            }}
