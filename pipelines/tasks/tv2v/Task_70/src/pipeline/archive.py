"""Pinned S3 source materialization and deterministic three-source census."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.config import Config

from . import config as defaults
from .media import bit_window_fov_diagnostics, probe, sha256


@dataclass(frozen=True)
class Candidate:
    """One exact, non-overlapping source window in canonical order."""

    source: str
    category: str
    pair_id: str
    input_path: Path
    target_path: Path
    input_member: str
    target_member: str
    raw_uri: str
    alignment_rule: str
    start_frame: int
    eligible_frames: int
    split_group: str
    stable_sha256: str | None = None
    bit_fov_valid_sampled_frames: int | None = None
    bit_median_target_uncovered_fraction: float | None = None
    bit_maximum_target_uncovered_fraction: float | None = None
    index: int = 0

    @property
    def end_frame(self) -> int:
        return self.start_frame + defaults.WINDOW_FRAMES

    @property
    def window_index(self) -> int:
        return self.start_frame // defaults.STRIDE_FRAMES

    @property
    def sample_id(self) -> str:
        if self.index < 1:
            raise ValueError("Candidate index has not been assigned")
        return f"{defaults.TASK_SLUG}_{self.index:09d}"

    @property
    def reference(self) -> str:
        if self.source == defaults.DEEPSTAB_DATASET:
            return f"DeepStab/Regular/{self.pair_id}@{self.start_frame}"
        if self.source == defaults.BIT_DATASET:
            return f"BIT/{self.category}{self.pair_id}@{self.start_frame}"
        return f"MotionStab/{self.category}/{self.pair_id}@{self.start_frame}"

    @property
    def split(self) -> str:
        digest = hashlib.sha256(
            f"{defaults.SPLIT_SEED}:{self.split_group}".encode("utf-8")
        ).digest()
        percentile = int.from_bytes(digest[:8], "big") % 100
        for name, upper_bound in defaults.SPLIT_THRESHOLDS:
            if percentile < upper_bound:
                return name
        raise AssertionError("Split thresholds do not cover 0..99")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


class SourceCorpus:
    """Materialize only the frozen Raw objects and reproduce the 1,303-item census."""

    def __init__(
        self,
        *,
        cache_root: Path = defaults.SOURCE_CACHE_ROOT,
        profile: str | None = None,
        region: str = defaults.REGION,
    ):
        self.cache_root = Path(cache_root)
        self.profile = profile
        self.region = region
        self._client = None

    @property
    def client(self):
        if self._client is None:
            session = boto3.Session(profile_name=self.profile, region_name=self.region)
            self._client = session.client(
                "s3",
                region_name=self.region,
                config=Config(
                    connect_timeout=30,
                    read_timeout=300,
                    retries={"max_attempts": 10, "mode": "adaptive"},
                ),
            )
        return self._client

    def _download(
        self,
        uri: str,
        destination: Path,
        *,
        expected_bytes: int,
        expected_etag: str | None = None,
        version_id: str | None = None,
    ) -> Path:
        bucket, key = parse_s3_uri(uri)
        request = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        head = self.client.head_object(**request)
        observed_etag = head.get("ETag", "").strip('"')
        if int(head["ContentLength"]) != expected_bytes:
            raise ValueError(f"Raw object size drift: {uri}")
        if expected_etag and observed_etag != expected_etag:
            raise ValueError(f"Raw object ETag drift: {uri}")
        if version_id and head.get("VersionId") != version_id:
            raise ValueError(f"Raw object version drift: {uri}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.is_file() and destination.stat().st_size == expected_bytes:
                return destination
            raise FileExistsError(f"Invalid cache collision: {destination}")
        temporary = destination.with_suffix(destination.suffix + ".part")
        if temporary.exists():
            raise FileExistsError(
                f"Interrupted cache object requires a new cache root: {temporary}"
            )
        extra = {"VersionId": version_id} if version_id else None
        if extra:
            self.client.download_file(bucket, key, str(temporary), ExtraArgs=extra)
        else:
            self.client.download_file(bucket, key, str(temporary))
        if temporary.stat().st_size != expected_bytes:
            raise IOError(f"Downloaded Raw object has wrong size: {uri}")
        os.replace(temporary, destination)
        return destination

    @staticmethod
    def _extract_zip_member(
        archive: zipfile.ZipFile,
        member: str,
        destination: Path,
    ) -> Path:
        info = archive.getinfo(member)
        if info.is_dir() or info.file_size <= 0:
            raise ValueError(f"Invalid ZIP member: {member}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.is_file() and destination.stat().st_size == info.file_size:
                return destination
            raise FileExistsError(f"Invalid extracted-member collision: {destination}")
        temporary = destination.with_suffix(destination.suffix + ".part")
        if temporary.exists():
            raise FileExistsError(
                f"Interrupted extraction requires a new cache root: {temporary}"
            )
        with archive.open(info) as source, temporary.open("xb") as target:
            shutil.copyfileobj(source, target, length=8 << 20)
        if temporary.stat().st_size != info.file_size:
            raise IOError(f"Extracted ZIP member has wrong size: {member}")
        os.replace(temporary, destination)
        return destination

    def _materialize_deepstab(self) -> list[tuple[str, Path, Path, str, str, str]]:
        archive_path = self._download(
            defaults.DEEPSTAB_RAW_URI,
            self.cache_root / "archives" / "deepstab-data.zip",
            expected_bytes=defaults.DEEPSTAB_BYTES,
            expected_etag=defaults.DEEPSTAB_ETAG,
            version_id=defaults.DEEPSTAB_VERSION_ID,
        )
        pattern = re.compile(r"^data/datas/Regular/(unstable|stable)/(\d+)\.avi$")
        pairs: dict[int, dict[str, str]] = {}
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            if len(infos) != 4_056 or archive.testzip() is not None:
                raise ValueError("DeepStab ZIP inventory or CRC validation failed")
            for info in infos:
                match = pattern.fullmatch(info.filename)
                if match:
                    role, pair_text = match.groups()
                    pair_id = int(pair_text)
                    if role in pairs.setdefault(pair_id, {}):
                        raise ValueError(f"Duplicate DeepStab member: {info.filename}")
                    pairs[pair_id][role] = info.filename
            if tuple(sorted(pairs)) != tuple(range(23)):
                raise ValueError("DeepStab pair IDs drifted from 0..22")
            result = []
            for pair_id in range(23):
                members = pairs[pair_id]
                if set(members) != {"unstable", "stable"}:
                    raise ValueError(f"Incomplete DeepStab pair: {pair_id}")
                pair_root = (
                    self.cache_root / "materialized-v2" / "deepstab" / str(pair_id)
                )
                input_path = self._extract_zip_member(
                    archive, members["unstable"], pair_root / "unstable.avi"
                )
                target_path = self._extract_zip_member(
                    archive, members["stable"], pair_root / "stable.avi"
                )
                result.append(
                    (
                        str(pair_id),
                        input_path,
                        target_path,
                        members["unstable"],
                        members["stable"],
                        defaults.DEEPSTAB_RAW_URI,
                    )
                )
        return result

    @staticmethod
    def _rar_tool() -> tuple[str, str]:
        if shutil.which("bsdtar"):
            return "bsdtar", "bsdtar"
        for name in ("7zz", "7z"):
            if shutil.which(name):
                return name, "7zip"
        raise RuntimeError("BIT/StabFR extraction requires bsdtar, 7zz, or 7z")

    def _materialize_bit(self) -> list[tuple[str, str, Path, Path, str, str, str]]:
        bucket, prefix = parse_s3_uri(defaults.BIT_RAW_PREFIX)
        response = self.client.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/")
        objects = [
            item
            for item in response.get("Contents", [])
            if re.fullmatch(
                rf"{re.escape(prefix)}/({'|'.join(defaults.BIT_CATEGORIES)})([1-5])\.rar",
                item["Key"],
            )
        ]
        if response.get("IsTruncated"):
            raise ValueError("Unexpectedly paginated BIT Raw prefix")
        if len(objects) != defaults.BIT_ARCHIVE_COUNT:
            raise ValueError(f"Expected 45 BIT archives, found {len(objects)}")
        if sum(int(item["Size"]) for item in objects) != defaults.BIT_ARCHIVE_BYTES:
            raise ValueError("BIT archive byte inventory drift")
        by_key = {item["Key"]: item for item in objects}
        tool, kind = self._rar_tool()
        result = []
        for category in defaults.BIT_CATEGORIES:
            for item_id in range(1, 6):
                stem = f"{category}{item_id}"
                key = f"{prefix}/{stem}.rar"
                item = by_key.get(key)
                if item is None:
                    raise ValueError(f"Missing BIT archive: {key}")
                archive_path = self._download(
                    f"s3://{bucket}/{key}",
                    self.cache_root / "archives" / "bit" / f"{stem}.rar",
                    expected_bytes=int(item["Size"]),
                    expected_etag=str(item["ETag"]).strip('"'),
                )
                pair_root = self.cache_root / "materialized-v2" / "bit" / stem
                if not pair_root.exists():
                    pair_root.mkdir(parents=True, exist_ok=False)
                    if kind == "bsdtar":
                        command = [tool, "-xf", str(archive_path), "-C", str(pair_root)]
                    else:
                        command = [tool, "x", "-y", f"-o{pair_root}", str(archive_path)]
                    completed = subprocess.run(command, capture_output=True, text=True)
                    if completed.returncode != 0:
                        raise RuntimeError(
                            f"Failed to extract {stem}: {completed.stderr[-1200:]}"
                        )
                media = sorted(
                    path
                    for path in pair_root.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".avi", ".mp4"}
                )
                inputs = [path for path in media if path.stem.lower() == "shaky"]
                targets = [
                    path
                    for path in media
                    if path.stem.lower() in {"groundtruth", "stabilization"}
                ]
                if len(media) != 2 or len(inputs) != 1 or len(targets) != 1:
                    raise ValueError(
                        f"BIT pair {stem} does not contain one approved pair"
                    )
                result.append(
                    (
                        category,
                        str(item_id),
                        inputs[0],
                        targets[0],
                        inputs[0].relative_to(pair_root).as_posix(),
                        targets[0].relative_to(pair_root).as_posix(),
                        f"s3://{bucket}/{key}",
                    )
                )
        return result

    def _materialize_motionstab(
        self,
    ) -> list[tuple[str, str, Path, Path, str, str, str]]:
        archive_path = self._download(
            defaults.MOTIONSTAB_RAW_URI,
            self.cache_root / "archives" / "motionstab.zip",
            expected_bytes=defaults.MOTIONSTAB_BYTES,
            expected_etag=defaults.MOTIONSTAB_ETAG,
        )
        if sha256(archive_path) != defaults.MOTIONSTAB_SHA256:
            raise ValueError("MotionStab ZIP SHA-256 drift")
        pattern = re.compile(
            rf"^MotionStab/({'|'.join(defaults.MOTIONSTAB_CATEGORIES)})/(\d+)-(stab|unstab)\.mp4$"
        )
        pairs: dict[tuple[str, int], dict[str, str]] = {}
        with zipfile.ZipFile(archive_path) as archive:
            if archive.testzip() is not None:
                raise ValueError("MotionStab ZIP CRC validation failed")
            for info in archive.infolist():
                match = pattern.fullmatch(info.filename)
                if match:
                    category, pair_text, role = match.groups()
                    key = category, int(pair_text)
                    if role in pairs.setdefault(key, {}):
                        raise ValueError(
                            f"Duplicate MotionStab member: {info.filename}"
                        )
                    pairs[key][role] = info.filename
            if len(pairs) != 220:
                raise ValueError(f"Expected 220 MotionStab pairs, found {len(pairs)}")
            result = []
            for category in defaults.MOTIONSTAB_CATEGORIES:
                category_pairs = sorted(
                    (pair_id, members)
                    for (observed_category, pair_id), members in pairs.items()
                    if observed_category == category
                )
                for pair_id, members in category_pairs:
                    if set(members) != {"unstab", "stab"}:
                        raise ValueError(
                            f"Incomplete MotionStab pair: {category}/{pair_id}"
                        )
                    pair_root = (
                        self.cache_root
                        / "materialized-v2"
                        / "motionstab"
                        / category
                        / str(pair_id)
                    )
                    input_path = self._extract_zip_member(
                        archive, members["unstab"], pair_root / "unstable.mp4"
                    )
                    target_path = self._extract_zip_member(
                        archive, members["stab"], pair_root / "stable.mp4"
                    )
                    result.append(
                        (
                            category,
                            str(pair_id),
                            input_path,
                            target_path,
                            members["unstab"],
                            members["stab"],
                            defaults.MOTIONSTAB_RAW_URI,
                        )
                    )
        return result

    @staticmethod
    def _windows(
        *,
        source: str,
        category: str,
        pair_id: str,
        input_path: Path,
        target_path: Path,
        input_member: str,
        target_member: str,
        raw_uri: str,
        eligible_frames: int,
        alignment_rule: str,
        split_group: str,
        stable_digest: str | None = None,
    ) -> list[Candidate]:
        return [
            Candidate(
                source=source,
                category=category,
                pair_id=pair_id,
                input_path=input_path,
                target_path=target_path,
                input_member=input_member,
                target_member=target_member,
                raw_uri=raw_uri,
                alignment_rule=alignment_rule,
                start_frame=start,
                eligible_frames=eligible_frames,
                split_group=split_group,
                stable_sha256=stable_digest,
            )
            for start in range(
                0,
                eligible_frames - defaults.WINDOW_FRAMES + 1,
                defaults.STRIDE_FRAMES,
            )
        ]

    def census(self) -> tuple[list[Candidate], dict]:
        candidates: list[Candidate] = []
        summary: dict[str, dict] = {}

        deep_pairs = self._materialize_deepstab()
        deep_eligible = 0
        for (
            pair_id,
            input_path,
            target_path,
            input_member,
            target_member,
            raw_uri,
        ) in deep_pairs:
            input_media, target_media = probe(input_path), probe(target_path)
            if (input_media["width"], input_media["height"]) != (
                target_media["width"],
                target_media["height"],
            ):
                raise ValueError(f"DeepStab geometry mismatch: {pair_id}")
            duration = min(
                input_media["duration_decimal"], target_media["duration_decimal"]
            )
            eligible = int(
                (duration * Decimal(defaults.FPS)).to_integral_value(
                    rounding=ROUND_FLOOR
                )
            )
            deep_eligible += eligible
            candidates.extend(
                self._windows(
                    source=defaults.DEEPSTAB_DATASET,
                    category="Regular",
                    pair_id=pair_id,
                    input_path=input_path,
                    target_path=target_path,
                    input_member=input_member,
                    target_member=target_member,
                    raw_uri=raw_uri,
                    eligible_frames=eligible,
                    alignment_rule="normalize each timestamp-zero stream to 30fps before windowing",
                    split_group=f"DeepStab/Regular/{pair_id}",
                )
            )
        summary[defaults.DEEPSTAB_DATASET] = {
            "pairs": len(deep_pairs),
            "eligible_frames": deep_eligible,
            "samples": len(candidates),
            "tail_frames": deep_eligible - len(candidates) * defaults.WINDOW_FRAMES,
        }

        bit_start = len(candidates)
        bit_pairs = self._materialize_bit()
        bit_eligible = 0
        bit_raw_windows = 0
        bit_excluded_references: list[str] = []
        bit_fov_metric_excluded_references: list[str] = []
        bit_source_pair_excluded_references: list[str] = []
        for (
            category,
            pair_id,
            input_path,
            target_path,
            input_member,
            target_member,
            raw_uri,
        ) in bit_pairs:
            input_media, target_media = probe(input_path), probe(target_path)
            if abs(input_media["fps"] - target_media["fps"]) > 0.001:
                raise ValueError(f"BIT FPS mismatch: {category}{pair_id}")
            if (input_media["width"], input_media["height"]) != (
                target_media["width"],
                target_media["height"],
            ):
                raise ValueError(f"BIT geometry mismatch: {category}{pair_id}")
            eligible = min(input_media["num_frames"], target_media["num_frames"])
            bit_eligible += eligible
            windows = self._windows(
                source=defaults.BIT_DATASET,
                category=category,
                pair_id=pair_id,
                input_path=input_path,
                target_path=target_path,
                input_member=input_member,
                target_member=target_member,
                raw_uri=raw_uri,
                eligible_frames=eligible,
                alignment_rule="matching native frame indices retimed to canonical 30fps",
                split_group=f"BIT/{category}{pair_id}",
            )
            bit_raw_windows += len(windows)
            source_pair_excluded = (
                f"BIT/{category}{pair_id}" in defaults.BIT_SOURCE_PAIR_EXCLUSIONS
            )
            for candidate in windows:
                fov = bit_window_fov_diagnostics(
                    candidate.input_path,
                    candidate.target_path,
                    candidate.start_frame,
                )
                if source_pair_excluded:
                    bit_excluded_references.append(candidate.reference)
                    bit_source_pair_excluded_references.append(candidate.reference)
                    continue
                if fov["decision"] == "EXCLUDE":
                    bit_excluded_references.append(candidate.reference)
                    bit_fov_metric_excluded_references.append(candidate.reference)
                    continue
                candidates.append(
                    replace(
                        candidate,
                        bit_fov_valid_sampled_frames=fov["valid_sampled_frames"],
                        bit_median_target_uncovered_fraction=(
                            fov["median_target_uncovered_fraction"]
                        ),
                        bit_maximum_target_uncovered_fraction=(
                            fov["maximum_target_uncovered_fraction"]
                        ),
                    )
                )
        bit_samples = len(candidates) - bit_start
        summary[defaults.BIT_DATASET] = {
            "pairs": len(bit_pairs),
            "eligible_frames": bit_eligible,
            "raw_complete_windows": bit_raw_windows,
            "samples": bit_samples,
            "tail_frames": bit_eligible - bit_raw_windows * defaults.WINDOW_FRAMES,
            "excluded_samples": len(bit_excluded_references),
            "excluded_frames": (
                len(bit_excluded_references) * defaults.WINDOW_FRAMES
            ),
            "excluded_references": tuple(bit_excluded_references),
            "fov_metric_excluded_samples": len(
                bit_fov_metric_excluded_references
            ),
            "fov_excluded_references": tuple(
                bit_fov_metric_excluded_references
            ),
            "source_pair_excluded_samples": len(
                bit_source_pair_excluded_references
            ),
            "source_pair_excluded_references": tuple(
                bit_source_pair_excluded_references
            ),
        }

        motion_start = len(candidates)
        motion_pairs = self._materialize_motionstab()
        motion_eligible = 0
        stable_windows: dict[str, int] = {}
        for (
            category,
            pair_id,
            input_path,
            target_path,
            input_member,
            target_member,
            raw_uri,
        ) in motion_pairs:
            input_media, target_media = probe(input_path), probe(target_path)
            if abs(input_media["fps"] - target_media["fps"]) > 0.001:
                raise ValueError(f"MotionStab FPS mismatch: {category}/{pair_id}")
            if input_media["num_frames"] != target_media["num_frames"]:
                raise ValueError(
                    f"MotionStab frame-count mismatch: {category}/{pair_id}"
                )
            if (input_media["width"], input_media["height"]) != (
                target_media["width"],
                target_media["height"],
            ):
                raise ValueError(f"MotionStab geometry mismatch: {category}/{pair_id}")
            eligible = input_media["num_frames"]
            stable_digest = sha256(target_path)
            window_count = eligible // defaults.WINDOW_FRAMES
            prior = stable_windows.setdefault(stable_digest, window_count)
            if prior != window_count:
                raise ValueError(
                    "A MotionStab stable group has inconsistent window counts"
                )
            motion_eligible += eligible
            candidates.extend(
                self._windows(
                    source=defaults.MOTIONSTAB_DATASET,
                    category=category,
                    pair_id=pair_id,
                    input_path=input_path,
                    target_path=target_path,
                    input_member=input_member,
                    target_member=target_member,
                    raw_uri=raw_uri,
                    eligible_frames=eligible,
                    alignment_rule="equal publisher frame indices retimed to canonical 30fps",
                    split_group=f"MotionStab/stable-sha256/{stable_digest}",
                    stable_digest=stable_digest,
                )
            )
        motion_samples = len(candidates) - motion_start
        summary[defaults.MOTIONSTAB_DATASET] = {
            "pairs": len(motion_pairs),
            "eligible_frames": motion_eligible,
            "samples": motion_samples,
            "tail_frames": motion_eligible - motion_samples * defaults.WINDOW_FRAMES,
            "stable_groups": len(stable_windows),
            "unique_target_windows": sum(stable_windows.values()),
        }

        for source, expected in defaults.SOURCE_EXPECTATIONS.items():
            if summary.get(source) != expected:
                raise ValueError(
                    f"{source} census drift: expected {expected}, found {summary.get(source)}"
                )
        if len(candidates) != defaults.EXPECTED_TOTAL_SAMPLES:
            raise ValueError(
                "Combined Task 70 census is not exactly "
                f"{defaults.EXPECTED_TOTAL_SAMPLES} samples"
            )
        indexed = [
            replace(candidate, index=index)
            for index, candidate in enumerate(candidates, 1)
        ]
        return indexed, {
            "window_frames": defaults.WINDOW_FRAMES,
            "stride_frames": defaults.STRIDE_FRAMES,
            "cross_sample_overlap_frames": 0,
            "sources": summary,
            "total_pairs": sum(record["pairs"] for record in summary.values()),
            "total_samples": len(indexed),
        }
