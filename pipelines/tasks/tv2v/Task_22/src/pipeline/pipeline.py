"""Deterministic How2Sign sentence-to-sign Gate B pipeline."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import boto3
import cv2
import matplotlib
from botocore.exceptions import ClientError
from PIL import ImageFont

from core import (
    TaskSample,
    compute_sample_fingerprint,
    validate_sample,
    video_metadata,
    write_sample,
)
from .config import (
    CRF,
    EXPECTED,
    EXPECTED_GEOMETRY_EXCLUSIONS,
    FONT_NAME,
    FONT_SIZE,
    HEIGHT,
    MANIFEST_KEYS,
    MAX_TOP_SUBTITLE_LINES,
    MAX_SUBTITLE_CHARACTERS_PER_SECOND,
    MARGIN_V,
    MEDIA_EXCLUSIONS_KEY,
    MIN_SUBTITLE_EXPOSURE_SECONDS,
    MISSING_EXCLUSIONS_KEY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESET,
    PRIMARY_ROOT,
    PROMPT,
    RAW_BUCKET,
    RECOVERY_MANIFEST_KEY,
    RECOVERY_ROOT,
    EXPECTED_RECOVERY_EXCLUSION_OVERLAP,
    SOURCE_DATASET,
    SUBTITLE_HORIZONTAL_MARGIN,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)

SPLITS = ("train", "val", "test")
REQUIRED_COLUMNS = {
    "VIDEO_ID", "SENTENCE_ID", "SENTENCE_NAME",
    "START_REALIGNED", "END_REALIGNED", "SENTENCE",
}


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    row: dict[str, str]
    source_tier: str
    source_key: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected an object")
        records.append(value)
    return records


def _rate(value: str) -> float:
    rate = float(Fraction(value))
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"invalid frame rate: {value}")
    return rate


def probe_video(path: Path, *, count_frames: bool = True) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,nb_read_frames,duration:"
        "format=duration", "-of", "json",
    ]
    if count_frames:
        command.insert(3, "-count_frames")
    result = subprocess.run(command + [str(path)], check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    fps = _rate(stream["avg_frame_rate"])
    frame_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    frames = int(frame_value)
    duration = float(stream.get("duration") or payload["format"]["duration"])
    if min(int(stream["width"]), int(stream["height"]), frames, duration) <= 0:
        raise ValueError(f"invalid media properties: {path}")
    return {
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": frames,
        "duration_seconds": duration,
    }


def _audio_stream_count(path: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return len(json.loads(result.stdout).get("streams", []))


def _has_faststart(path: Path) -> bool:
    """Return whether the top-level MP4 moov atom precedes media data."""
    moov_offset: int | None = None
    mdat_offset: int | None = None
    with path.open("rb") as handle:
        file_size = path.stat().st_size
        offset = 0
        while offset + 8 <= file_size:
            handle.seek(offset)
            header = handle.read(8)
            size = int.from_bytes(header[:4], "big")
            atom_type = header[4:8]
            header_size = 8
            if size == 1:
                extended = handle.read(8)
                if len(extended) != 8:
                    return False
                size = int.from_bytes(extended, "big")
                header_size = 16
            elif size == 0:
                size = file_size - offset
            if size < header_size or offset + size > file_size:
                return False
            if atom_type == b"moov":
                moov_offset = offset
            elif atom_type == b"mdat":
                mdat_offset = offset
            if moov_offset is not None and mdat_offset is not None:
                return moov_offset < mdat_offset
            offset += size
    return False


def _subtitle_lines(sentence: str) -> list[str]:
    """Wrap words using the exact bundled font and rendered horizontal safe area."""
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if not font_path.is_file():
        raise RuntimeError(f"bundled DejaVu Sans font is missing: {font_path}")
    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    usable_width = WIDTH - (2 * SUBTITLE_HORIZONTAL_MARGIN)
    lines: list[str] = []
    current = ""
    for word in sentence.split():
        candidate = f"{current} {word}".strip()
        if current and font.getlength(candidate) > usable_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def _subtitle_layout(sentence: str) -> str:
    """Use the lower region alone, or split overflow after four upper lines."""
    if len(_subtitle_lines(sentence)) <= MAX_TOP_SUBTITLE_LINES:
        return "bottom"
    return "split_top_bottom"


def _required_subtitle_exposure(sentence: str) -> float:
    return max(
        MIN_SUBTITLE_EXPOSURE_SECONDS,
        len(sentence) / MAX_SUBTITLE_CHARACTERS_PER_SECOND,
    )


def _filter_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _subtitle_visible_in_input(path: Path) -> bool:
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or frame_count <= 0:
        capture.release()
        return False
    for index in sorted({0, frame_count // 2, frame_count - 1}):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            return False
        bright = (frame[:, :, 0] > 180) & (frame[:, :, 1] > 180) & (frame[:, :, 2] > 180)
        if int(bright.sum()) < 20:
            capture.release()
            return False
    capture.release()
    return True


class Task22Pipeline:
    def __init__(
        self,
        output_root: Path,
        work_root: Path,
        *,
        region: str = "us-east-2",
        publish_prefix: str | None = None,
        expected_head_sha: str | None = None,
    ) -> None:
        self.output_root = Path(output_root)
        self.work_root = Path(work_root)
        self.s3 = boto3.client("s3", region_name=region)
        self.publish_prefix = publish_prefix.strip("/") if publish_prefix else None
        self.expected_head_sha = expected_head_sha
        if expected_head_sha and not re.fullmatch(r"[0-9a-f]{40}", expected_head_sha):
            raise ValueError("expected head must be a full lowercase Git SHA")
        if self.publish_prefix:
            required = re.fullmatch(
                rf"validation/{TASK_ID}_{TASK_NAME}/pr-\d+/"
                rf"{expected_head_sha}/gate-b-v\d+",
                self.publish_prefix,
            )
            if not expected_head_sha or not required:
                raise ValueError(
                    "publication requires an exact-head, PR-bound, versioned Gate B prefix"
                )

    def _download(self, key: str, relative: str) -> Path:
        destination = self.work_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and destination.stat().st_size:
            return destination
        temporary = destination.with_suffix(destination.suffix + ".partial")
        self.s3.download_file(RAW_BUCKET, key, str(temporary))
        if not temporary.stat().st_size:
            raise ValueError(f"empty S3 object: s3://{RAW_BUCKET}/{key}")
        temporary.replace(destination)
        return destination

    def _manifest(self, split: str) -> list[dict[str, str]]:
        path = self._download(MANIFEST_KEYS[split], f"manifests/{split}.tsv")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if not rows or not REQUIRED_COLUMNS.issubset(rows[0]):
            raise ValueError(f"invalid How2Sign manifest: {path}")
        if any(not row["SENTENCE"].strip() for row in rows):
            raise ValueError(f"empty sentence in manifest: {split}")
        return rows

    @staticmethod
    def _identity(record: dict[str, Any]) -> tuple[str, str]:
        split = record.get("split") or record.get("SPLIT")
        name = record.get("sentence_name") or record.get("SENTENCE_NAME")
        if split not in SPLITS or not isinstance(name, str) or not name:
            raise ValueError("ledger row lacks split/sentence_name")
        return split, name

    def inventory(self) -> tuple[list[Candidate], dict[str, Any]]:
        missing_path = self._download(MISSING_EXCLUSIONS_KEY, "ledgers/missing_exclusions.jsonl")
        media_path = self._download(
            MEDIA_EXCLUSIONS_KEY,
            f"ledgers/{Path(MEDIA_EXCLUSIONS_KEY).name}",
        )
        recovery_path = self._download(RECOVERY_MANIFEST_KEY, "ledgers/recovery_manifest.jsonl")
        missing_rows = _read_jsonl(missing_path)
        media_rows = _read_jsonl(media_path)
        recovery_rows = _read_jsonl(recovery_path)

        exclusions: dict[tuple[str, str], str] = {}
        for ledger_name, rows in (("missing", missing_rows), ("media", media_rows)):
            for record in rows:
                identity = self._identity(record)
                reason = record.get("reason")
                if identity in exclusions or not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"duplicate or unreasoned {ledger_name} exclusion: {identity}")
                exclusions[identity] = reason
        geometry_rows = [
            record for record in media_rows
            if record.get("reason") == "source_geometry_mismatch"
        ]
        if len(geometry_rows) != EXPECTED_GEOMETRY_EXCLUSIONS:
            raise ValueError(
                "unexpected source-geometry exclusion count: "
                f"expected {EXPECTED_GEOMETRY_EXCLUSIONS}, got {len(geometry_rows)}"
            )
        if any(
            record.get("split") != "train"
            or record.get("source_tier") != "primary"
            or (record.get("width"), record.get("height")) != (1920, 1080)
            or (record.get("expected_width"), record.get("expected_height")) != (1280, 720)
            for record in geometry_rows
        ):
            raise ValueError("invalid source-geometry exclusion record")
        recovery: dict[tuple[str, str], dict[str, Any]] = {}
        for record in recovery_rows:
            identity = self._identity(record)
            if identity in recovery:
                raise ValueError(f"duplicate recovery identity: {identity}")
            recovery[identity] = record
        recovery_exclusions = set(recovery) & set(exclusions)
        if len(recovery_exclusions) != EXPECTED_RECOVERY_EXCLUSION_OVERLAP:
            raise ValueError(
                "unexpected recovery/exclusion overlap count: "
                f"expected {EXPECTED_RECOVERY_EXCLUSION_OVERLAP}, got {len(recovery_exclusions)}"
            )
        if any(
            exclusions[identity] != "subtitle_exposure_below_required"
            for identity in recovery_exclusions
        ):
            raise ValueError("recovery/exclusion overlap lacks approved exposure reason")

        counts = {
            split: {"manifest": 0, "primary": 0, "recovery": 0, "excluded": 0, "eligible": 0}
            for split in SPLITS
        }
        candidates: list[Candidate] = []
        seen: set[tuple[str, str]] = set()
        for split in SPLITS:
            rows = sorted(self._manifest(split), key=lambda row: row["SENTENCE_NAME"].encode("utf-8"))
            for row in rows:
                identity = (split, row["SENTENCE_NAME"])
                if identity in seen:
                    raise ValueError(f"duplicate manifest identity: {identity}")
                seen.add(identity)
                counts[split]["manifest"] += 1
                if identity in exclusions:
                    counts[split]["excluded"] += 1
                    continue
                if identity in recovery:
                    tier = "recovery"
                    source_key = (
                        f"{RECOVERY_ROOT}/sentence_level/{split}/raw_videos/"
                        f"{row['SENTENCE_NAME']}.mp4"
                    )
                else:
                    tier = "primary"
                    source_key = (
                        f"{PRIMARY_ROOT}/sentence_level/{split}/raw_videos/"
                        f"{row['SENTENCE_NAME']}.mp4"
                    )
                counts[split][tier] += 1
                counts[split]["eligible"] += 1
                _subtitle_layout(row["SENTENCE"].strip())
                candidates.append(Candidate(len(candidates), split, row, tier, source_key))

        for category, expected_by_split in EXPECTED.items():
            for split, expected in expected_by_split.items():
                actual = counts[split][category]
                if actual != expected:
                    raise ValueError(
                        f"frozen inventory mismatch {category}/{split}: expected {expected}, got {actual}"
                    )
        if set(recovery) - seen or set(exclusions) - seen:
            raise ValueError("ledger contains identity absent from official manifests")
        return candidates, {
            "counts_by_split": counts,
            "counts_total": {
                key: sum(counts[split][key] for split in SPLITS)
                for key in ("manifest", "primary", "recovery", "excluded", "eligible")
            },
        }

    def selected(
        self,
        *,
        num_samples: int | None = None,
        candidate_indices: Iterable[int] | None = None,
    ) -> tuple[list[Candidate], dict[str, Any]]:
        candidates, report = self.inventory()
        if candidate_indices is not None:
            requested = set(candidate_indices)
            invalid = sorted(index for index in requested if index < 0 or index >= len(candidates))
            if invalid:
                raise ValueError(f"candidate indices outside frozen inventory: {invalid}")
            return [candidate for candidate in candidates if candidate.index in requested], report
        return candidates[:num_samples] if num_samples is not None else candidates, report

    def _source(self, candidate: Candidate) -> Path:
        return self._download(
            candidate.source_key,
            f"videos/{candidate.source_tier}/{candidate.split}/{candidate.row['SENTENCE_NAME']}.mp4",
        )

    @staticmethod
    def _validate_source(candidate: Candidate, path: Path) -> dict[str, Any]:
        info = probe_video(path)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
             "-f", "null", "-"],
            check=True, capture_output=True,
        )
        expected_duration = (
            float(candidate.row["END_REALIGNED"]) - float(candidate.row["START_REALIGNED"])
        )
        if abs(info["duration_seconds"] - expected_duration) > max(0.25, 0.20 * expected_duration):
            raise ValueError(f"source/TSV duration mismatch: {candidate.sample_id}")
        if abs(info["num_frames"] / info["fps"] - info["duration_seconds"]) > max(
            0.10, 2.0 / info["fps"]
        ):
            raise ValueError(f"source frame-duration mismatch: {candidate.sample_id}")
        effective_exposure = info["num_frames"] / info["fps"]
        required_exposure = _required_subtitle_exposure(candidate.row["SENTENCE"].strip())
        if effective_exposure < required_exposure:
            raise ValueError(
                f"source subtitle exposure below required: {candidate.sample_id} "
                f"({effective_exposure:.9f} < {required_exposure:.9f})"
            )
        if info["width"] != WIDTH or info["height"] != HEIGHT:
            raise ValueError(f"source geometry is not {WIDTH}x{HEIGHT}: {candidate.sample_id}")
        return info

    @staticmethod
    def _ass_text(value: str) -> str:
        return value.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")

    def _render(
        self,
        candidate: Candidate,
        source: Path,
        temporary: Path,
    ) -> tuple[Path, Path]:
        subtitle = temporary / "subtitle.ass"
        sentence = candidate.row["SENTENCE"].strip()
        subtitle_lines = _subtitle_lines(sentence)
        subtitle_layout = _subtitle_layout(sentence)
        if subtitle_layout == "bottom":
            bottom_text = r"\N".join(self._ass_text(line) for line in subtitle_lines)
            dialogue = (
                "Dialogue: 0,0:00:00.00,9:59:59.00,Bottom,,0,0,0,,"
                f"{bottom_text}\n"
            )
        else:
            top_text = r"\N".join(
                self._ass_text(line)
                for line in subtitle_lines[:MAX_TOP_SUBTITLE_LINES]
            )
            bottom_text = r"\N".join(
                self._ass_text(line)
                for line in subtitle_lines[MAX_TOP_SUBTITLE_LINES:]
            )
            dialogue = (
                "Dialogue: 0,0:00:00.00,9:59:59.00,Top,,0,0,0,,"
                f"{top_text}\n"
                "Dialogue: 0,0:00:00.00,9:59:59.00,Bottom,,0,0,0,,"
                f"{bottom_text}\n"
            )
        subtitle.write_text(
            "[Script Info]\nScriptType: v4.00+\nPlayResX: 1280\nPlayResY: 720\nWrapStyle: 0\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Top,{FONT_NAME},{FONT_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
            f"0,0,0,0,100,100,0,0,1,2,0,8,"
            f"{SUBTITLE_HORIZONTAL_MARGIN},{SUBTITLE_HORIZONTAL_MARGIN},{MARGIN_V},1\n"
            f"Style: Bottom,{FONT_NAME},{FONT_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
            f"0,0,0,0,100,100,0,0,1,2,0,2,"
            f"{SUBTITLE_HORIZONTAL_MARGIN},{SUBTITLE_HORIZONTAL_MARGIN},{MARGIN_V},1\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            f"{dialogue}",
            encoding="utf-8",
        )
        input_video = temporary / "input_video.mp4"
        target_video = temporary / "target_video.mp4"
        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        font_file = font_dir / "DejaVuSans.ttf"
        if not font_file.is_file():
            raise RuntimeError(f"bundled DejaVu Sans font is missing: {font_file}")
        subtitle_filter = f"subtitles=subtitle.ass:fontsdir='{_filter_path(font_dir)}'"
        filters = {
            input_video: f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill,{subtitle_filter}",
            target_video: subtitle_filter,
        }
        for destination, video_filter in filters.items():
            result = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-i", str(source.resolve()), "-map", "0:v:0", "-vf", video_filter,
                    "-an", "-fps_mode", "passthrough", "-c:v", "libx264",
                    "-preset", PRESET, "-crf", str(CRF), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(destination.resolve()),
                ],
                cwd=temporary, capture_output=True, text=True,
            )
            if result.returncode:
                raise RuntimeError(f"ffmpeg render failed: {result.stderr.strip()}")
        return input_video, target_video

    @staticmethod
    def _media(filename: str, observed: dict[str, int | float]) -> dict[str, Any]:
        return {
            "file": filename,
            "width": int(observed["width"]),
            "height": int(observed["height"]),
            "fps": float(observed["fps"]),
            "num_frames": int(observed["num_frames"]),
        }

    def _metadata(
        self,
        candidate: Candidate,
        input_video: Path,
        target_video: Path,
    ) -> dict[str, Any]:
        input_observed = video_metadata(input_video)
        target_observed = video_metadata(target_video)
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": candidate.split,
                "sample_id": candidate.row["SENTENCE_NAME"],
                "uri": f"s3://{RAW_BUCKET}/{candidate.source_key}",
            },
            "media": {
                "input": self._media("input_video.mp4", input_observed),
                "target": self._media("target_video.mp4", target_observed),
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.expected_head_sha,
            },
            "optional": {
                "sentence_id": candidate.row["SENTENCE_ID"],
                "video_id": candidate.row["VIDEO_ID"],
                "sentence": candidate.row["SENTENCE"].strip(),
                "start_realigned_seconds": float(candidate.row["START_REALIGNED"]),
                "end_realigned_seconds": float(candidate.row["END_REALIGNED"]),
                "source_tier": candidate.source_tier,
                "subtitle_layout": _subtitle_layout(candidate.row["SENTENCE"].strip()),
                "effective_exposure_seconds": (
                    int(target_observed["num_frames"]) / float(target_observed["fps"])
                ),
                "required_exposure_seconds": _required_subtitle_exposure(
                    candidate.row["SENTENCE"].strip()
                ),
            },
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        return metadata

    def _validate_relationship(self, candidate: Candidate, sample_dir: Path) -> None:
        validate_sample(sample_dir)
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"non-exact prompt: {candidate.sample_id}")
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        detailed = {
            role: probe_video(sample_dir / f"{role}_video.mp4")
            for role in ("input", "target")
        }
        expected_source = {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": candidate.row["SENTENCE_NAME"],
            "uri": f"s3://{RAW_BUCKET}/{candidate.source_key}",
        }
        expected_optional = {
            "sentence_id": candidate.row["SENTENCE_ID"],
            "video_id": candidate.row["VIDEO_ID"],
            "sentence": candidate.row["SENTENCE"].strip(),
            "start_realigned_seconds": float(candidate.row["START_REALIGNED"]),
            "end_realigned_seconds": float(candidate.row["END_REALIGNED"]),
            "source_tier": candidate.source_tier,
            "subtitle_layout": _subtitle_layout(candidate.row["SENTENCE"].strip()),
            "effective_exposure_seconds": (
                detailed["target"]["num_frames"] / detailed["target"]["fps"]
            ),
            "required_exposure_seconds": _required_subtitle_exposure(
                candidate.row["SENTENCE"].strip()
            ),
        }
        if metadata["source"] != expected_source or metadata["optional"] != expected_optional:
            raise ValueError(f"source identity mismatch: {candidate.sample_id}")
        for role, info in detailed.items():
            if (
                info["codec_name"] != "h264"
                or info["pix_fmt"] != "yuv420p"
                or info["width"] != WIDTH
                or info["height"] != HEIGHT
                or _audio_stream_count(sample_dir / f"{role}_video.mp4")
                or not _has_faststart(sample_dir / f"{role}_video.mp4")
            ):
                raise ValueError(f"{role} encoding contract failed: {candidate.sample_id}")
        for key in ("width", "height", "fps", "num_frames", "duration_seconds"):
            tolerance = 0.001 if key == "fps" else 0.05 if key == "duration_seconds" else 0
            if abs(float(detailed["input"][key]) - float(detailed["target"][key])) > tolerance:
                raise ValueError(f"input/target {key} mismatch: {candidate.sample_id}")
        def digest(path: Path) -> str:
            value = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    value.update(chunk)
            return value.hexdigest()
        if digest(sample_dir / "input_video.mp4") == digest(sample_dir / "target_video.mp4"):
            raise ValueError(f"input and target are byte-identical: {candidate.sample_id}")
        if not _subtitle_visible_in_input(sample_dir / "input_video.mp4"):
            raise ValueError(f"subtitle is not visible throughout input: {candidate.sample_id}")

    def _upload(self, sample_dir: Path) -> None:
        assert self.publish_prefix
        for filename in sorted(path.name for path in sample_dir.iterdir()):
            source = sample_dir / filename
            key = f"{self.publish_prefix}/{sample_dir.name}/{filename}"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            try:
                remote = self.s3.head_object(Bucket=RAW_BUCKET, Key=key)
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey"}:
                    raise
            else:
                if (
                    int(remote["ContentLength"]) == source.stat().st_size
                    and remote.get("Metadata", {}).get("sha256") == digest
                ):
                    continue
                raise FileExistsError(
                    f"refusing to overwrite conflicting S3 object: s3://{RAW_BUCKET}/{key}"
                )
            try:
                with source.open("rb") as stream:
                    self.s3.put_object(
                        Bucket=RAW_BUCKET,
                        Key=key,
                        Body=stream,
                        Metadata={"sha256": digest},
                        IfNoneMatch="*",
                    )
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") not in {
                    "PreconditionFailed",
                    "412",
                }:
                    raise
                remote = self.s3.head_object(Bucket=RAW_BUCKET, Key=key)
                if (
                    int(remote["ContentLength"]) != source.stat().st_size
                    or remote.get("Metadata", {}).get("sha256") != digest
                ):
                    raise FileExistsError(
                        f"conflicting S3 object after conditional PUT: "
                        f"s3://{RAW_BUCKET}/{key}"
                    ) from error

    def generate(
        self,
        *,
        num_samples: int | None = None,
        candidate_indices: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        selected, inventory = self.selected(
            num_samples=num_samples, candidate_indices=candidate_indices,
        )
        result = {"selected": len(selected), "created": 0, "skipped": 0, **inventory}
        for candidate in selected:
            destination = self.output_root / candidate.sample_id
            if destination.exists():
                self._validate_relationship(candidate, destination)
                result["skipped"] += 1
            else:
                source = self._source(candidate)
                self._validate_source(candidate, source)
                with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-") as temp_name:
                    temporary = Path(temp_name)
                    input_video, target_video = self._render(candidate, source, temporary)
                    metadata = self._metadata(candidate, input_video, target_video)
                    write_sample(
                        TaskSample(candidate.sample_id, input_video, target_video, PROMPT, metadata),
                        self.output_root,
                    )
                self._validate_relationship(candidate, destination)
                result["created"] += 1
            if self.publish_prefix:
                self._upload(destination)
        return result
