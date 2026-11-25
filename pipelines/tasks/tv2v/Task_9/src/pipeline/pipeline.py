"""Task 9 paired REDS deblurring and Vimeo-90K denoising pipeline."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.config import Config

from core import (
    TaskSample,
    compute_sample_fingerprint,
    publish_sample,
    resolve_clean_commit,
    sample_exists,
    validate_sample,
    video_metadata,
    write_sample,
)

from . import config as defaults


@dataclass(frozen=True)
class Candidate:
    """One deterministic paired restoration sample."""

    index: int
    dataset_key: str
    dataset: str
    split: str
    source_id: str
    source_sequence: str
    source_ordinal: int
    window_ordinal: int
    window_start: int
    window_end: int
    input_archive: str
    target_archive: str
    input_prefix: str
    target_prefix: str
    input_members: tuple[str, ...]
    target_members: tuple[str, ...]
    frame_names: tuple[str, ...]
    degradation: str
    prompt: str

    @property
    def sample_id(self) -> str:
        return f"{defaults.TASK_SLUG}_{self.index:09d}"


class S3RangeFile(io.RawIOBase):
    """Seekable, cached S3 reader used only for bounded representative generation."""

    def __init__(
        self,
        client,
        bucket: str,
        key: str,
        version_id: str,
        cache_root: Path,
        block_size: int = 1 << 20,
        max_memory_blocks: int = 32,
    ):
        self.client = client
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        self.block_size = block_size
        self.max_memory_blocks = max_memory_blocks
        self.size = client.head_object(
            Bucket=bucket,
            Key=key,
            VersionId=version_id,
        )["ContentLength"]
        self.position = 0
        self.memory_cache: OrderedDict[int, bytes] = OrderedDict()
        object_id = hashlib.sha256(
            f"{bucket}/{key}/version={version_id}/block-size={block_size}".encode(
                "utf-8"
            )
        ).hexdigest()
        self.disk_cache = Path(cache_root) / object_id
        self.disk_cache.mkdir(parents=True, exist_ok=True)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            new_position = offset
        elif whence == os.SEEK_CUR:
            new_position = self.position + offset
        elif whence == os.SEEK_END:
            new_position = self.size + offset
        else:
            raise ValueError(f"Invalid seek mode: {whence}")
        if new_position < 0:
            raise ValueError("Negative seek position")
        self.position = min(new_position, self.size)
        return self.position

    def _block(self, block_index: int) -> bytes:
        if block_index in self.memory_cache:
            payload = self.memory_cache.pop(block_index)
            self.memory_cache[block_index] = payload
            return payload
        start = block_index * self.block_size
        expected_size = min(self.block_size, self.size - start)
        cache_path = self.disk_cache / f"{block_index:012d}.bin"
        if cache_path.is_file() and cache_path.stat().st_size == expected_size:
            payload = cache_path.read_bytes()
        else:
            end = start + expected_size - 1
            last_error = None
            for attempt in range(6):
                try:
                    body = self.client.get_object(
                        Bucket=self.bucket,
                        Key=self.key,
                        VersionId=self.version_id,
                        Range=f"bytes={start}-{end}",
                    )["Body"]
                    payload = body.read()
                    if len(payload) != expected_size:
                        raise IOError(
                            f"Short S3 range read for {self.key}: expected {expected_size}, "
                            f"received {len(payload)}"
                        )
                    break
                except Exception as error:
                    last_error = error
                    if attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 15))
            if last_error is not None and "payload" not in locals():
                raise last_error
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, cache_path)
        self.memory_cache[block_index] = payload
        while len(self.memory_cache) > self.max_memory_blocks:
            self.memory_cache.popitem(last=False)
        return payload

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.position
        remaining = min(size, self.size - self.position)
        pieces = []
        while remaining:
            block_index = self.position // self.block_size
            block_offset = self.position % self.block_size
            block = self._block(block_index)
            take = min(remaining, len(block) - block_offset)
            if take <= 0:
                break
            pieces.append(block[block_offset:block_offset + take])
            self.position += take
            remaining -= take
        return b"".join(pieces)

    def readinto(self, buffer) -> int:
        payload = self.read(len(buffer))
        buffer[:len(payload)] = payload
        return len(payload)


def _parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _s3_join(prefix: str, relative: str) -> str:
    return f"{prefix.rstrip('/')}/{relative.lstrip('/')}"


def _member_uri(raw_uri: str, archive: str, member_prefix: str) -> str:
    return f"{_s3_join(raw_uri, archive)}#{member_prefix.rstrip('/')}/"


def _frame_names_digest(frame_names: tuple[str, ...]) -> str:
    canonical = json.dumps(frame_names, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _group_png_members(archive: zipfile.ZipFile, root: str) -> dict[str, tuple[str, ...]]:
    """Return direct <unit>/<frame>.png members below one archive root."""
    normalized_root = root.rstrip("/") + "/"
    grouped: dict[str, list[str]] = {}
    seen: set[str] = set()
    for member in archive.namelist():
        if not member.startswith(normalized_root) or not member.endswith(".png"):
            continue
        if member in seen:
            raise ValueError(f"Duplicate ZIP member: {member}")
        seen.add(member)
        relative = member[len(normalized_root):]
        parts = relative.split("/")
        if len(parts) != 2 or not all(parts):
            continue
        grouped.setdefault(parts[0], []).append(member)
    return {unit: tuple(sorted(members)) for unit, members in grouped.items()}


def _group_nested_png_members(
    archive: zipfile.ZipFile, root: str
) -> dict[str, tuple[str, ...]]:
    """Return direct <group>/<unit>/<frame>.png members below one archive root."""
    normalized_root = root.rstrip("/") + "/"
    grouped: dict[str, list[str]] = {}
    seen: set[str] = set()
    for member in archive.namelist():
        if not member.startswith(normalized_root) or not member.endswith(".png"):
            continue
        if member in seen:
            raise ValueError(f"Duplicate ZIP member: {member}")
        seen.add(member)
        relative = member[len(normalized_root):]
        parts = relative.split("/")
        if len(parts) != 3 or not all(parts):
            continue
        unit = f"{parts[0]}/{parts[1]}"
        grouped.setdefault(unit, []).append(member)
    return {unit: tuple(sorted(members)) for unit, members in grouped.items()}


def _png_geometry(payload: bytes, label: str) -> tuple[int, int]:
    if (
        len(payload) < 24
        or payload[:8] != b"\x89PNG\r\n\x1a\n"
        or payload[12:16] != b"IHDR"
    ):
        raise ValueError(f"Unreadable PNG: {label}")
    width = int.from_bytes(payload[16:20], "big")
    height = int.from_bytes(payload[20:24], "big")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG geometry: {label}")
    return width, height


def encode_frames(
    frame_bytes: list[bytes], output: Path, *, fps: int = defaults.FPS, width: int = defaults.WIDTH
) -> dict[str, int | float]:
    """Encode ordered PNG bytes with the approved Task 9 media parameters."""
    if not frame_bytes:
        raise ValueError("Cannot encode an empty frame sequence")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task9-frames-") as temporary_name:
        temporary = Path(temporary_name)
        for index, payload in enumerate(frame_bytes):
            (temporary / f"{index:08d}.png").write_bytes(payload)
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(temporary / "%08d.png"),
            "-vf",
            f"scale={width}:-2:flags=lanczos",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(f"FFmpeg failed: {completed.stderr[-800:]}")
    return video_metadata(output)


def _codec_metadata(path: Path) -> tuple[str, str]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    return streams[0].get("codec_name", ""), streams[0].get("pix_fmt", "")


def validate_task_sample(sample_dir: Path) -> None:
    """Enforce Task 9 v5's source-specific paired restoration relationship."""
    sample_dir = Path(sample_dir)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_sample(
        sample_dir,
        expected_commit=metadata["pipeline"]["commit"],
        require_1_2=True,
    )
    input_path = sample_dir / "input_video.mp4"
    target_path = sample_dir / "target_video.mp4"
    input_media = video_metadata(input_path)
    target_media = video_metadata(target_path)
    if input_media != target_media:
        raise ValueError("Task 9 input and target must have identical media properties")
    if input_media["width"] != defaults.WIDTH:
        raise ValueError(f"Task 9 videos must be {defaults.WIDTH} px wide")
    if abs(float(input_media["fps"]) - defaults.FPS) > 0.01:
        raise ValueError(f"Task 9 videos must be {defaults.FPS} FPS")
    for role, media_path in (("input", input_path), ("target", target_path)):
        codec, pixel_format = _codec_metadata(media_path)
        if codec != "h264" or pixel_format != "yuv420p":
            raise ValueError(f"Task 9 {role} must be H.264/yuv420p")
    if input_path.read_bytes() == target_path.read_bytes():
        raise ValueError("Task 9 input and target must not be byte-identical")

    source = metadata["source"]
    optional = metadata.get("optional", {})
    pairing = optional.get("pairing", {})
    dataset = source.get("dataset")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if dataset == defaults.REDS_DATASET:
        if source.get("split") not in {"validation", "train"}:
            raise ValueError("Unrecognized REDS split")
        expected_prompt = defaults.PROMPT_REDS
        expected_degradation = "motion_blur"
        expected_frames = defaults.WINDOW_FRAMES
        window_ordinal = pairing.get("window_ordinal")
        if window_ordinal not in range(defaults.WINDOWS_PER_SEQUENCE):
            raise ValueError("metadata.optional.pairing.window_ordinal is invalid")
        start = pairing.get("window_start")
        end = pairing.get("window_end")
        if (
            not isinstance(start, int)
            or start not in range(0, 100, defaults.WINDOW_STRIDE)
            or end != start + defaults.WINDOW_FRAMES
        ):
            raise ValueError("metadata.optional.pairing window bounds are invalid")
        source_ordinal = pairing.get("source_ordinal")
        if (
            not isinstance(source_ordinal, int)
            or not 0 <= source_ordinal < defaults.EXPECTED_REDS_SEQUENCES
        ):
            raise ValueError("metadata.optional.pairing.source_ordinal is invalid")
        expected_index = source_ordinal * defaults.WINDOWS_PER_SEQUENCE + window_ordinal
    elif dataset == defaults.VIMEO_DATASET:
        if source.get("split") != "test":
            raise ValueError("Unrecognized Vimeo-90K split")
        expected_prompt = defaults.PROMPT_VIMEO
        expected_degradation = "additive_noise"
        expected_frames = defaults.VIMEO_NATIVE_FRAMES
        if pairing.get("window_ordinal") != 0:
            raise ValueError("Vimeo native clips must use window_ordinal 0")
        if (
            pairing.get("window_start") != 0
            or pairing.get("window_end") != defaults.VIMEO_NATIVE_FRAMES
        ):
            raise ValueError("Vimeo native clip bounds are invalid")
        source_ordinal = pairing.get("source_ordinal")
        vimeo_start = defaults.EXPECTED_REDS_SEQUENCES
        vimeo_end = vimeo_start + defaults.EXPECTED_VIMEO_SEQUENCES
        if (
            not isinstance(source_ordinal, int)
            or not vimeo_start <= source_ordinal < vimeo_end
        ):
            raise ValueError("metadata.optional.pairing.source_ordinal is invalid")
        expected_index = (
            defaults.EXPECTED_REDS_TOTAL + source_ordinal - vimeo_start
        )
    else:
        raise ValueError(f"Unrecognized Task 9 dataset: {dataset}")

    if input_media["num_frames"] != expected_frames:
        raise ValueError(
            f"Task 9 {dataset} videos must contain {expected_frames} frames"
        )
    if prompt != expected_prompt:
        raise ValueError("Prompt does not match the source-specific Task 9 rule")
    if optional.get("degradation") != expected_degradation:
        raise ValueError("metadata.optional.degradation does not match the source")
    if pairing.get("num_frames") != input_media["num_frames"]:
        raise ValueError("Raw pairing frame count does not match encoded media")
    first_frame = pairing.get("first_frame")
    last_frame = pairing.get("last_frame")
    if (
        not isinstance(first_frame, str)
        or not isinstance(last_frame, str)
        or first_frame >= last_frame
    ):
        raise ValueError("metadata.optional.pairing frame-name bounds are invalid")
    expected_sample_id = f"{defaults.TASK_SLUG}_{expected_index:09d}"
    if sample_dir.name != expected_sample_id:
        raise ValueError("sample ID does not match source/window deterministic ordering")
    digest = pairing.get("frame_names_sha256", "")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("metadata.optional.pairing.frame_names_sha256 is invalid")
    target_uri = pairing.get("target_uri", "")
    if not isinstance(target_uri, str) or not target_uri.startswith("s3://"):
        raise ValueError("metadata.optional.pairing.target_uri must be an S3 URI")
    if target_uri == source.get("uri"):
        raise ValueError("Input and paired-target Raw URIs must differ")


class TaskPipeline:
    def __init__(self, config: dict | None = None):
        values = config or {}
        self.raw_root = Path(values.get("raw_root", defaults.RAW_ROOT))
        self.raw_s3_uri = str(values.get("raw_s3_uri", defaults.RAW_S3_URI)).rstrip("/")
        self.stage = str(values.get("stage", "local"))
        self.pr_number = values.get("pr_number")
        self.head_sha = values.get("head_sha")
        self.approved_merge_commit = values.get("approved_merge_commit")
        self.generation_run_id = values.get("generation_run_id")
        self.repository_root = Path(
            values.get("repository_root", Path(__file__).resolve().parents[2])
        )
        self.pipeline_commit = self._pipeline_commit()
        self.publish_uri = self._publication_uri()
        self.output_root = Path(values.get("output_root", self._default_output_root()))
        self.profile = values.get("profile")
        self.region = str(values.get("region", defaults.REGION))
        self.num_samples = values.get("num_samples")
        sample_indices = values.get("sample_indices")
        self.sample_indices = (
            tuple(sorted(set(sample_indices)))
            if sample_indices is not None
            else None
        )
        self.resume = bool(values.get("resume", True))
        self.strict_inventory = bool(values.get("strict_inventory", True))
        self.range_read = bool(values.get("range_read", False))
        self.range_cache_root = Path(
            values.get("range_cache_root", self.raw_root / ".range-cache")
        )
        self.source_inventory_path = values.get("source_inventory")
        self.source_inventory_sha256 = values.get("source_inventory_sha256")
        self.source_objects = self._load_source_inventory()
        self._s3 = None
        self._run_archive_stack: ExitStack | None = None
        self._run_archives: dict[str, zipfile.ZipFile] = {}
        self.last_run_report: dict | None = None
        if self.num_samples is not None and self.sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if self.num_samples is not None and int(self.num_samples) < 1:
            raise ValueError("num_samples must be at least 1")
        if self.sample_indices is not None:
            if not self.sample_indices or self.sample_indices[0] < 0:
                raise ValueError("sample_indices must contain non-negative indices")
            if self.sample_indices[-1] >= defaults.EXPECTED_TOTAL:
                raise ValueError(f"sample indices must be below {defaults.EXPECTED_TOTAL}")

    def _load_source_inventory(self) -> dict[str, dict]:
        if self.stage == "local":
            if (
                self.source_inventory_path is None
                and self.source_inventory_sha256 is None
            ):
                return {}
            if self.source_inventory_path is None or not isinstance(
                self.source_inventory_sha256, str
            ):
                raise ValueError(
                    "source inventory path and SHA-256 must be provided together"
                )
        elif self.source_inventory_path is None or not isinstance(
            self.source_inventory_sha256, str
        ):
            raise ValueError(
                "formal generation requires a source inventory and SHA-256"
            )
        path = Path(self.source_inventory_path)
        payload = path.read_bytes()
        observed_digest = hashlib.sha256(payload).hexdigest()
        if observed_digest != self.source_inventory_sha256:
            raise ValueError("source inventory SHA-256 differs from the manifest")
        inventory = json.loads(payload)
        expected_keys = {
            "schema_version",
            "created_at_utc",
            "task",
            "raw_prefix",
            "bucket_versioning",
            "source_order",
            "object_count",
            "total_bytes",
            "objects",
        }
        if set(inventory) != expected_keys:
            raise ValueError("source inventory fields are invalid")
        if inventory["schema_version"] != "task9-v5-source-inventory/1":
            raise ValueError("source inventory schema is invalid")
        if inventory["task"] != defaults.TASK_SLUG:
            raise ValueError("source inventory Task identity is invalid")
        if inventory["raw_prefix"].rstrip("/") != self.raw_s3_uri:
            raise ValueError("source inventory Raw prefix differs")
        if inventory["bucket_versioning"] != "Enabled":
            raise ValueError("source inventory does not prove bucket versioning")
        if inventory["source_order"] != [
            "REDS validation",
            "REDS train",
            "Vimeo-90K test",
        ]:
            raise ValueError("source inventory ordering differs from Task 9 v5")
        objects = inventory["objects"]
        if not isinstance(objects, list) or len(objects) != 6:
            raise ValueError("source inventory must contain six Task 9 archives")
        expected_relatives = {
            "REDS/val_blur.zip",
            "REDS/val_sharp.zip",
            "REDS/train_blur.zip",
            "REDS/train_sharp.zip",
            "vimeo90k/vimeo_denoising_test.zip",
            "vimeo90k/vimeo_test_clean.zip",
        }
        by_relative = {}
        for item in objects:
            uri = item.get("uri")
            version_id = item.get("version_id")
            if not isinstance(uri, str) or not uri.startswith(self.raw_s3_uri + "/"):
                raise ValueError("source inventory contains an invalid URI")
            relative = uri.removeprefix(self.raw_s3_uri + "/")
            if relative in by_relative:
                raise ValueError("source inventory contains a duplicate archive")
            if not isinstance(version_id, str) or not version_id:
                raise ValueError("source inventory contains an invalid VersionId")
            if not isinstance(item.get("bytes"), int) or item["bytes"] <= 0:
                raise ValueError("source inventory contains an invalid object size")
            if not isinstance(item.get("etag"), str) or not item["etag"]:
                raise ValueError("source inventory contains an invalid ETag")
            if not isinstance(item.get("checksums"), dict) or not item["checksums"]:
                raise ValueError("source inventory contains no S3 checksum")
            by_relative[relative] = item
        if set(by_relative) != expected_relatives:
            raise ValueError("source inventory archive set differs from Task 9 v5")
        if inventory["object_count"] != 6 or inventory["total_bytes"] != sum(
            item["bytes"] for item in objects
        ):
            raise ValueError("source inventory aggregate counts are invalid")
        return by_relative

    def _publication_uri(self) -> str | None:
        if self.stage == "local":
            if self.pr_number is not None or self.head_sha is not None:
                raise ValueError("PR number and head SHA are valid only for validation stage")
            if self.approved_merge_commit is not None:
                raise ValueError("approved merge commit is valid only for final stage")
            if self.generation_run_id is not None:
                raise ValueError("generation run ID is valid only for formal generation")
            return None
        if self.stage == "validation":
            if (
                not isinstance(self.pr_number, int)
                or self.pr_number < 1
                or not isinstance(self.head_sha, str)
                or not re.fullmatch(r"[0-9a-f]{40}", self.head_sha)
            ):
                raise ValueError("validation stage requires a PR number and exact head SHA")
            if self.approved_merge_commit is not None:
                raise ValueError("approved merge commit is valid only for final stage")
            if not isinstance(self.generation_run_id, str) or not re.fullmatch(
                r"[0-9a-f]{64}", self.generation_run_id
            ):
                raise ValueError("validation stage requires a Workflow 3.5 generation run ID")
            return f"{defaults.VALIDATION_S3_URI}/{self.generation_run_id}/gate-b"
        if self.stage == "final":
            if self.pr_number is not None or self.head_sha is not None:
                raise ValueError("PR number and head SHA are valid only for validation stage")
            if (
                not isinstance(self.approved_merge_commit, str)
                or not re.fullmatch(r"[0-9a-f]{40}", self.approved_merge_commit)
            ):
                raise ValueError("final stage requires the merged Gate-B commit")
            if not isinstance(self.generation_run_id, str) or not re.fullmatch(
                r"[0-9a-f]{64}", self.generation_run_id
            ):
                raise ValueError("final stage requires a Workflow 3.5 generation run ID")
            return defaults.FINAL_S3_URI
        raise ValueError(f"Unknown publication stage: {self.stage}")

    def _pipeline_commit(self) -> str:
        if self.stage in {"validation", "final"}:
            commit = resolve_clean_commit(self.repository_root)
            expected = self.head_sha if self.stage == "validation" else self.approved_merge_commit
            if commit != expected:
                raise ValueError(
                    f"{self.stage} generation commit {commit} differs from authorized {expected}"
                )
            return commit
        completed = subprocess.run(
            ["git", "-C", str(self.repository_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        commit = completed.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("local pipeline commit is not a full lowercase Git SHA")
        return commit

    def _default_output_root(self) -> Path:
        if self.stage == "local":
            return defaults.LOCAL_OUTPUT_ROOT
        if self.stage == "validation":
            return (
                defaults.VALIDATION_OUTPUT_ROOT
                / "runs"
                / str(self.generation_run_id)
                / "gate-b"
            )
        return defaults.FINAL_OUTPUT_ROOT / "runs" / str(self.generation_run_id)

    @property
    def s3(self):
        if self._s3 is None:
            session = boto3.Session(profile_name=self.profile, region_name=self.region)
            self._s3 = session.client(
                "s3",
                region_name=self.region,
                config=Config(
                    connect_timeout=30,
                    read_timeout=300,
                    retries={"max_attempts": 10, "mode": "adaptive"},
                ),
            )
        return self._s3

    def _archive(self, relative: str) -> Path:
        destination = self.raw_root / relative
        if (
            self.stage == "local"
            and not self.source_objects
            and destination.is_file()
            and destination.stat().st_size > 0
        ):
            return destination
        bucket, prefix = _parse_s3(self.raw_s3_uri)
        destination.parent.mkdir(parents=True, exist_ok=True)
        key = f"{prefix}/{relative}" if prefix else relative
        if self.stage == "local" and not self.source_objects:
            self.s3.download_file(bucket, key, str(destination))
            if not destination.is_file() or destination.stat().st_size <= 0:
                raise RuntimeError(
                    f"Downloaded Raw archive is empty: s3://{bucket}/{key}"
                )
            return destination
        source = self.source_objects[relative]
        identity_path = destination.with_suffix(destination.suffix + ".source.json")
        expected_identity = {
            "uri": source["uri"],
            "version_id": source["version_id"],
            "bytes": source["bytes"],
            "etag": source["etag"],
        }
        if destination.exists() or identity_path.exists():
            if not destination.is_file() or not identity_path.is_file():
                raise FileExistsError(f"Incomplete formal Raw cache: {destination}")
            observed_identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if (
                observed_identity != expected_identity
                or destination.stat().st_size != source["bytes"]
            ):
                raise FileExistsError(
                    f"Formal Raw cache identity collision: {destination}"
                )
            return destination
        temporary = destination.with_suffix(destination.suffix + ".part")
        self.s3.download_file(
            bucket,
            key,
            str(temporary),
            ExtraArgs={"VersionId": source["version_id"]},
        )
        if not temporary.is_file() or temporary.stat().st_size != source["bytes"]:
            raise RuntimeError(f"Downloaded Raw archive is empty: s3://{bucket}/{key}")
        os.replace(temporary, destination)
        temporary_identity = identity_path.with_suffix(identity_path.suffix + ".part")
        temporary_identity.write_text(
            json.dumps(expected_identity, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_identity, identity_path)
        return destination

    @contextmanager
    def _open_archive(self, relative: str):
        local = self.raw_root / relative
        if local.exists():
            with zipfile.ZipFile(self._archive(relative)) as archive:
                yield archive
            return
        if not self.range_read:
            with zipfile.ZipFile(self._archive(relative)) as archive:
                yield archive
            return
        bucket, prefix = _parse_s3(self.raw_s3_uri)
        key = f"{prefix}/{relative}" if prefix else relative
        source = self.source_objects.get(relative)
        version_id = (
            source["version_id"]
            if source is not None
            else self.s3.head_object(Bucket=bucket, Key=key).get("VersionId")
        )
        if not isinstance(version_id, str) or not version_id:
            raise ValueError(f"S3 source lacks VersionId: s3://{bucket}/{key}")
        stream = S3RangeFile(
            self.s3,
            bucket,
            key,
            version_id,
            self.range_cache_root,
        )
        with zipfile.ZipFile(stream) as archive:
            yield archive

    def _reds_candidates(
        self, split: str, start_source_ordinal: int, expected_units: int
    ) -> list[Candidate]:
        input_archive = f"REDS/{split}_blur.zip"
        target_archive = f"REDS/{split}_sharp.zip"
        input_root = f"{split}/{split}_blur"
        target_root = f"{split}/{split}_sharp"
        with self._open_archive(input_archive) as input_zip, self._open_archive(
            target_archive
        ) as target_zip:
            input_groups = _group_png_members(input_zip, input_root)
            target_groups = _group_png_members(target_zip, target_root)
        if set(input_groups) != set(target_groups):
            missing_target = sorted(set(input_groups) - set(target_groups))
            missing_input = sorted(set(target_groups) - set(input_groups))
            raise ValueError(
                f"REDS {split} unit mismatch; missing target={missing_target[:5]}, "
                f"missing input={missing_input[:5]}"
            )
        clip_ids = sorted(input_groups)
        if self.strict_inventory and len(clip_ids) != expected_units:
            raise ValueError(f"Expected {expected_units} REDS {split} clips, found {len(clip_ids)}")
        candidates = []
        for source_offset, clip_id in enumerate(clip_ids):
            input_members = input_groups[clip_id]
            target_members = target_groups[clip_id]
            input_names = tuple(Path(name).name for name in input_members)
            target_names = tuple(Path(name).name for name in target_members)
            if input_names != target_names:
                raise ValueError(f"REDS {split}/{clip_id} frame-name mismatch")
            if self.strict_inventory and len(input_names) != 100:
                raise ValueError(f"Expected 100 REDS frames for {split}/{clip_id}")
            if not input_names:
                raise ValueError(f"Empty REDS unit: {split}/{clip_id}")
            source_ordinal = start_source_ordinal + source_offset
            for window_ordinal in range(defaults.WINDOWS_PER_SEQUENCE):
                window_start = window_ordinal * defaults.WINDOW_STRIDE
                window_end = window_start + defaults.WINDOW_FRAMES
                window_input = input_members[window_start:window_end]
                window_target = target_members[window_start:window_end]
                window_names = input_names[window_start:window_end]
                if (
                    len(window_input) != defaults.WINDOW_FRAMES
                    or len(window_target) != defaults.WINDOW_FRAMES
                    or len(window_names) != defaults.WINDOW_FRAMES
                ):
                    raise ValueError(
                        f"Incomplete REDS window {split}/{clip_id}/{window_start}:{window_end}"
                    )
                candidates.append(Candidate(
                    index=source_ordinal * defaults.WINDOWS_PER_SEQUENCE + window_ordinal,
                    dataset_key="REDS",
                    dataset=defaults.REDS_DATASET,
                    split="validation" if split == "val" else "train",
                    source_id=(
                        f"{split}/{clip_id}/window-{window_start:03d}-{window_end - 1:03d}"
                    ),
                    source_sequence=f"{split}/{clip_id}",
                    source_ordinal=source_ordinal,
                    window_ordinal=window_ordinal,
                    window_start=window_start,
                    window_end=window_end,
                    input_archive=input_archive,
                    target_archive=target_archive,
                    input_prefix=f"{input_root}/{clip_id}",
                    target_prefix=f"{target_root}/{clip_id}",
                    input_members=window_input,
                    target_members=window_target,
                    frame_names=window_names,
                    degradation="motion_blur",
                    prompt=defaults.PROMPT_REDS,
                ))
        return candidates

    def _vimeo_candidates(self) -> list[Candidate]:
        input_archive = "vimeo90k/vimeo_denoising_test.zip"
        target_archive = "vimeo90k/vimeo_test_clean.zip"
        input_root = "vimeo_denoising_test/input"
        target_root = "vimeo_test_clean/sequences"
        with self._open_archive(input_archive) as input_zip, self._open_archive(
            target_archive
        ) as target_zip:
            input_groups = _group_nested_png_members(input_zip, input_root)
            target_groups = _group_nested_png_members(target_zip, target_root)
        if set(input_groups) != set(target_groups):
            missing_target = sorted(set(input_groups) - set(target_groups))
            missing_input = sorted(set(target_groups) - set(input_groups))
            raise ValueError(
                "Vimeo-90K unit mismatch; "
                f"missing target={missing_target[:5]}, missing input={missing_input[:5]}"
            )
        clip_ids = sorted(input_groups)
        if (
            self.strict_inventory
            and len(clip_ids) != defaults.EXPECTED_VIMEO_SEQUENCES
        ):
            raise ValueError(
                f"Expected {defaults.EXPECTED_VIMEO_SEQUENCES} Vimeo-90K clips, "
                f"found {len(clip_ids)}"
            )
        candidates = []
        for vimeo_ordinal, clip_id in enumerate(clip_ids):
            input_members = input_groups[clip_id]
            target_members = target_groups[clip_id]
            input_names = tuple(Path(name).name for name in input_members)
            target_names = tuple(Path(name).name for name in target_members)
            if input_names != target_names:
                raise ValueError(f"Vimeo-90K {clip_id} frame-name mismatch")
            expected_names = tuple(
                f"im{index}.png"
                for index in range(1, defaults.VIMEO_NATIVE_FRAMES + 1)
            )
            if input_names != expected_names:
                raise ValueError(
                    f"Expected exact Vimeo-90K im1-im{defaults.VIMEO_NATIVE_FRAMES} "
                    f"frame set for {clip_id}"
                )
            source_ordinal = defaults.EXPECTED_REDS_SEQUENCES + vimeo_ordinal
            candidates.append(
                Candidate(
                    index=defaults.EXPECTED_REDS_TOTAL + vimeo_ordinal,
                    dataset_key="vimeo90k",
                    dataset=defaults.VIMEO_DATASET,
                    split="test",
                    source_id=f"test/{clip_id}",
                    source_sequence=f"test/{clip_id}",
                    source_ordinal=source_ordinal,
                    window_ordinal=0,
                    window_start=0,
                    window_end=defaults.VIMEO_NATIVE_FRAMES,
                    input_archive=input_archive,
                    target_archive=target_archive,
                    input_prefix=f"{input_root}/{clip_id}",
                    target_prefix=f"{target_root}/{clip_id}",
                    input_members=input_members,
                    target_members=target_members,
                    frame_names=input_names,
                    degradation="additive_noise",
                    prompt=defaults.PROMPT_VIMEO,
                )
            )
        return candidates

    def candidates(self) -> list[Candidate]:
        if self.sample_indices is not None:
            requested = set(self.sample_indices)
            selected: list[Candidate] = []
            validation_count = (
                defaults.EXPECTED_REDS_VALIDATION * defaults.WINDOWS_PER_SEQUENCE
            )
            if any(index < validation_count for index in requested):
                selected.extend(
                    candidate for candidate in self._reds_candidates(
                        "val", 0, defaults.EXPECTED_REDS_VALIDATION
                    ) if candidate.index in requested
                )
            if any(
                validation_count <= index < defaults.EXPECTED_REDS_TOTAL
                for index in requested
            ):
                selected.extend(
                    candidate for candidate in self._reds_candidates(
                        "train",
                        defaults.EXPECTED_REDS_VALIDATION,
                        defaults.EXPECTED_REDS_TRAIN,
                    ) if candidate.index in requested
                )
            if any(index >= defaults.EXPECTED_REDS_TOTAL for index in requested):
                selected.extend(
                    candidate
                    for candidate in self._vimeo_candidates()
                    if candidate.index in requested
                )
            selected.sort(key=lambda candidate: candidate.index)
            if {candidate.index for candidate in selected} != requested:
                raise ValueError("One or more requested sample indices do not exist")
            return selected

        limit = int(self.num_samples) if self.num_samples is not None else None
        selected = self._reds_candidates("val", 0, defaults.EXPECTED_REDS_VALIDATION)
        if limit is not None and len(selected) >= limit:
            return selected[:limit]
        selected.extend(
            self._reds_candidates(
                "train",
                defaults.EXPECTED_REDS_VALIDATION,
                defaults.EXPECTED_REDS_TRAIN,
            )
        )
        if limit is not None and len(selected) >= limit:
            return selected[:limit]
        selected.extend(self._vimeo_candidates())
        if limit is None and self.strict_inventory and len(selected) != defaults.EXPECTED_TOTAL:
            raise ValueError(
                f"Expected {defaults.EXPECTED_TOTAL} total candidates, "
                f"found {len(selected)}"
            )
        return selected[:limit] if limit is not None else selected

    def _cached_archive(self, relative: str) -> zipfile.ZipFile:
        if self._run_archive_stack is None:
            raise RuntimeError("run archive cache is not active")
        if relative not in self._run_archives:
            self._run_archives[relative] = self._run_archive_stack.enter_context(
                self._open_archive(relative)
            )
        return self._run_archives[relative]

    def _read_candidate_frames(self, candidate: Candidate) -> tuple[list[bytes], list[bytes]]:
        if self._run_archive_stack is None:
            with self._open_archive(candidate.input_archive) as input_zip:
                input_frames = [input_zip.read(name) for name in candidate.input_members]
            with self._open_archive(candidate.target_archive) as target_zip:
                target_frames = [target_zip.read(name) for name in candidate.target_members]
        else:
            input_zip = self._cached_archive(candidate.input_archive)
            target_zip = self._cached_archive(candidate.target_archive)
            input_frames = [input_zip.read(name) for name in candidate.input_members]
            target_frames = [target_zip.read(name) for name in candidate.target_members]
        if (
            len(input_frames) != len(target_frames)
            or len(input_frames) != len(candidate.frame_names)
        ):
            raise ValueError(f"Raw frame count mismatch for {candidate.source_id}")
        reference_geometry = None
        for frame_name, input_frame, target_frame in zip(
            candidate.frame_names, input_frames, target_frames
        ):
            if input_frame == target_frame:
                raise ValueError(
                    f"Raw input and target are byte-identical at "
                    f"{candidate.source_id}/{frame_name}"
                )
            input_geometry = _png_geometry(input_frame, f"input:{candidate.source_id}/{frame_name}")
            target_geometry = _png_geometry(
                target_frame,
                f"target:{candidate.source_id}/{frame_name}",
            )
            if input_geometry != target_geometry:
                raise ValueError(
                    f"Raw paired geometry mismatch at {candidate.source_id}/{frame_name}"
                )
            if reference_geometry is None:
                reference_geometry = input_geometry
            elif input_geometry != reference_geometry:
                raise ValueError(f"Raw geometry changes within {candidate.source_id}")
        return input_frames, target_frames

    def _metadata(
        self,
        candidate: Candidate,
        input_media: dict[str, int | float],
        target_media: dict[str, int | float],
    ) -> dict:
        metadata = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": defaults.TASK_ID,
                "name": defaults.TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": candidate.dataset,
                "split": candidate.split,
                "sample_id": candidate.source_id,
                "uri": _member_uri(
                    self.raw_s3_uri, candidate.input_archive, candidate.input_prefix
                ),
            },
            "media": {
                "input": {"file": "input_video.mp4", **input_media},
                "target": {"file": "target_video.mp4", **target_media},
            },
            "pipeline": {
                "name": defaults.TASK_NAME,
                "version": defaults.PIPELINE_VERSION,
                "commit": self.pipeline_commit,
            },
            "optional": {
                "degradation": candidate.degradation,
                "pairing": {
                    "target_uri": _member_uri(
                        self.raw_s3_uri, candidate.target_archive, candidate.target_prefix
                    ),
                    "source_sequence": candidate.source_sequence,
                    "source_ordinal": candidate.source_ordinal,
                    "window_ordinal": candidate.window_ordinal,
                    "window_start": candidate.window_start,
                    "window_end": candidate.window_end,
                    "first_frame": candidate.frame_names[0],
                    "last_frame": candidate.frame_names[-1],
                    "frame_names_sha256": _frame_names_digest(candidate.frame_names),
                    "num_frames": len(candidate.frame_names),
                },
            },
        }
        metadata["identity"] = {
            "sample_fingerprint": compute_sample_fingerprint(metadata)
        }
        return metadata

    def _render(self, candidate: Candidate) -> Path:
        input_frames, target_frames = self._read_candidate_frames(candidate)
        with tempfile.TemporaryDirectory(prefix="task9-render-") as temporary_name:
            temporary = Path(temporary_name)
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            input_media = encode_frames(input_frames, input_path)
            target_media = encode_frames(target_frames, target_path)
            if input_media != target_media:
                raise ValueError(f"Encoded media mismatch for {candidate.source_id}")
            metadata = self._metadata(candidate, input_media, target_media)
            output = write_sample(
                TaskSample(
                    candidate.sample_id,
                    candidate.prompt,
                    input_path,
                    target_path,
                    metadata,
                ),
                self.output_root,
            )
        validate_task_sample(output)
        return output

    def run(self) -> list[Path]:
        outputs: list[Path] = []
        candidate_count = 0
        remote_skipped = 0
        local_reused = 0
        rendered = 0
        published = 0
        self.output_root.mkdir(parents=True, exist_ok=True)
        candidates = self.candidates()
        with ExitStack() as stack:
            self._run_archive_stack = stack
            self._run_archives = {}
            try:
                for candidate in candidates:
                    candidate_count += 1
                    local_destination = self.output_root / candidate.sample_id
                    if self.resume and self.publish_uri and sample_exists(
                        candidate.sample_id,
                        self.publish_uri,
                        expected_commit=self.pipeline_commit,
                        s3_client=self.s3,
                    ):
                        print(
                            f"[skip] {candidate.sample_id} already exists in {self.stage}",
                            flush=True,
                        )
                        remote_skipped += 1
                        continue
                    if self.resume and local_destination.exists():
                        validate_task_sample(local_destination)
                        output = local_destination
                        print(
                            f"[reuse] {candidate.sample_id} already exists locally",
                            flush=True,
                        )
                        local_reused += 1
                    else:
                        output = self._render(candidate)
                        rendered += 1
                    if self.publish_uri:
                        publish_sample(
                            output,
                            self.publish_uri,
                            expected_commit=self.pipeline_commit,
                            s3_client=self.s3,
                        )
                        published += 1
                    outputs.append(output)
                    print(f"[ok] {candidate.sample_id}", flush=True)
            finally:
                self._run_archives = {}
                self._run_archive_stack = None
        self.last_run_report = {
            "schema_version": "task9-v5-generation-run-report/1",
            "stage": self.stage,
            "pipeline_commit": self.pipeline_commit,
            "generation_run_id": self.generation_run_id,
            "publication_uri": self.publish_uri,
            "candidate_count": candidate_count,
            "remote_skipped": remote_skipped,
            "local_reused": local_reused,
            "rendered": rendered,
            "published": published,
            "retained_outputs": len(outputs),
        }
        return outputs
