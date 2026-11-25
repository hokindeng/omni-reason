"""Pinned TartanAir Raw acquisition, extraction, and candidate discovery."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from core import sha256_file

from .config import SAMPLE_PREFIX

IMAGE_NAME = re.compile(r"^(\d{6})_left\.png$")
DEPTH_NAME = re.compile(r"^(\d{6})_left_depth\.npy$")


@dataclass(frozen=True)
class FramePoint:
    frame_id: int
    rgb_path: Path
    depth_path: Path


@dataclass(frozen=True)
class Candidate:
    index: int
    environment: str
    difficulty: str
    trajectory: str
    source_pair: dict[str, Any]
    trajectory_root: Path
    offset: int
    points: tuple[FramePoint, ...]

    @property
    def sample_id(self) -> str:
        return f"{SAMPLE_PREFIX}{self.index:09d}"

    @property
    def source_id(self) -> str:
        return (
            f"{self.environment}:{self.difficulty}:{self.trajectory}:"
            f"{self.points[0].frame_id:06d}-{self.points[-1].frame_id:06d}"
        )


def load_raw_manifest(
    path: str | Path,
    source_manifest: dict[str, Any],
    *,
    source_manifest_sha256: str,
) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "schema",
        "pipeline_commit",
        "source_manifest_sha256",
        "raw_s3_prefix",
        "objects",
    }
    if set(manifest) != required:
        raise ValueError("Raw manifest fields differ")
    if manifest["schema"] != "task502-tartanair-raw-manifest/1":
        raise ValueError("Raw manifest schema differs")
    if manifest["source_manifest_sha256"] != source_manifest_sha256:
        raise ValueError("Raw manifest source identity differs")
    if manifest["raw_s3_prefix"] != source_manifest["raw_s3_prefix"]:
        raise ValueError("Raw manifest S3 prefix differs")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["pipeline_commit"]):
        raise ValueError("Raw manifest pipeline_commit must be a full commit")
    expected = {
        record["path"]: record
        for pair in source_manifest["archive_pairs"]
        for record in (pair["image"], pair["depth"])
    }
    objects = manifest["objects"]
    if not isinstance(objects, list) or len(objects) != len(expected):
        raise ValueError("Raw manifest object count differs")
    observed: dict[str, dict[str, Any]] = {}
    for record in objects:
        if set(record) != {
            "path",
            "bytes",
            "sha256",
            "s3_uri",
            "version_id",
            "etag",
        }:
            raise ValueError("Raw manifest object fields differ")
        path_key = record["path"]
        if path_key in observed or path_key not in expected:
            raise ValueError("Raw manifest contains duplicate/unexpected path")
        source = expected[path_key]
        if (record["bytes"], record["sha256"]) != (
            source["bytes"],
            source["sha256"],
        ):
            raise ValueError("Raw manifest object identity differs")
        expected_uri = f"{source_manifest['raw_s3_prefix']}{path_key}"
        if record["s3_uri"] != expected_uri or not record["version_id"]:
            raise ValueError("Raw manifest S3 identity is incomplete")
        if not record["etag"]:
            raise ValueError("Raw manifest ETag is empty")
        observed[path_key] = record
    if list(observed) != sorted(observed):
        raise ValueError("Raw manifest objects must use canonical path order")
    return manifest


def _raw_object_map(raw_manifest: dict[str, Any] | None) -> dict[str, Any]:
    if raw_manifest is None:
        return {}
    return {record["path"]: record for record in raw_manifest["objects"]}


def _download_raw_object(
    source: dict[str, Any],
    raw: dict[str, Any],
    *,
    raw_cache: Path,
    client: Any,
) -> Path:
    archive_root = raw_cache / "archives"
    archive_root.mkdir(parents=True, exist_ok=True)
    path = archive_root / f"{source['sha256']}.zip"
    if path.exists():
        if (
            not path.is_file()
            or path.stat().st_size != source["bytes"]
            or sha256_file(path) != source["sha256"]
        ):
            raise FileExistsError(f"Raw cache collision differs: {path}")
        return path
    temporary = path.with_suffix(".zip.partial")
    if temporary.exists():
        raise FileExistsError(f"unresolved Raw partial: {temporary}")
    parsed = urlparse(raw["s3_uri"])
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("Raw object must use an S3 URI")
    client.download_file(
        parsed.netloc,
        parsed.path.lstrip("/"),
        str(temporary),
        ExtraArgs={"VersionId": raw["version_id"]},
    )
    if (
        temporary.stat().st_size != source["bytes"]
        or sha256_file(temporary) != source["sha256"]
    ):
        raise ValueError(f"downloaded Raw identity mismatch: {raw['s3_uri']}")
    temporary.rename(path)
    return path


def _safe_zip_target(info: zipfile.ZipInfo, destination: Path) -> Path:
    pure = PurePosixPath(info.filename)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"unsafe path in Raw ZIP: {info.filename}")
    unix_mode = info.external_attr >> 16
    if unix_mode and stat.S_ISLNK(unix_mode):
        raise ValueError(f"unsafe symlink in Raw ZIP: {info.filename}")
    target = destination.joinpath(*pure.parts)
    resolved = destination.resolve()
    target_resolved = target.resolve()
    if target_resolved != resolved and resolved not in target_resolved.parents:
        raise ValueError(f"unsafe path traversal in Raw ZIP: {info.filename}")
    return target


def _extract_modality(
    archive_path: Path,
    destination: Path,
    *,
    environment: str,
    difficulty: str,
    modality: str,
) -> None:
    prefix = f"{environment}/{difficulty}/"
    expected_dir = "image_left" if modality == "image" else "depth_left"
    expected_pattern = IMAGE_NAME if modality == "image" else DEPTH_NAME
    extracted = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            pure = PurePosixPath(info.filename)
            if info.is_dir() or len(pure.parts) != 5:
                continue
            if (
                "/".join(pure.parts[:2]) + "/" != prefix
                or pure.parts[3] != expected_dir
                or expected_pattern.fullmatch(pure.name) is None
            ):
                continue
            target = _safe_zip_target(info, destination)
            if target.exists():
                raise FileExistsError(f"duplicate Raw ZIP member: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.partial")
            with (
                archive.open(info) as source_handle,
                temporary.open("xb") as target_handle,
            ):
                shutil.copyfileobj(source_handle, target_handle, length=1024 * 1024)
            temporary.rename(target)
            extracted += 1
    if extracted == 0:
        raise ValueError(f"Raw ZIP lacks {expected_dir} frames: {archive_path}")


def _extracted_pair(
    pair: dict[str, Any],
    image_archive: Path,
    depth_archive: Path,
    raw_cache: Path,
) -> Path:
    identity = {
        role: {
            "path": pair[role]["path"],
            "bytes": pair[role]["bytes"],
            "sha256": pair[role]["sha256"],
        }
        for role in ("image", "depth")
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    extraction_root = raw_cache / "extracted" / digest
    pair_root = extraction_root / pair["environment"] / pair["difficulty"]
    marker = extraction_root / ".tv2v-extraction.json"
    if extraction_root.exists():
        if (
            not pair_root.is_dir()
            or not marker.is_file()
            or json.loads(marker.read_text(encoding="utf-8")) != identity
        ):
            raise FileExistsError(
                f"Raw extraction collision differs: {extraction_root}"
            )
        return pair_root
    extraction_root.parent.mkdir(parents=True, exist_ok=True)
    staging = extraction_root.with_name(f".{extraction_root.name}.extracting")
    if staging.exists():
        raise FileExistsError(f"unresolved extraction staging path: {staging}")
    staging.mkdir()
    try:
        _extract_modality(
            image_archive,
            staging,
            environment=pair["environment"],
            difficulty=pair["difficulty"],
            modality="image",
        )
        _extract_modality(
            depth_archive,
            staging,
            environment=pair["environment"],
            difficulty=pair["difficulty"],
            modality="depth",
        )
        (staging / ".tv2v-extraction.json").write_text(
            json.dumps(identity, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(extraction_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return pair_root


def _local_pair(raw_root: Path, environment: str, difficulty: str) -> Path:
    expected = raw_root / environment / difficulty
    if expected.is_dir():
        return expected
    matches = sorted(
        path
        for path in raw_root.rglob(difficulty)
        if path.is_dir() and path.parent.name == environment
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one extracted {environment}/{difficulty} below {raw_root}"
        )
    return matches[0]


def materialize_sources(
    source_manifest: dict[str, Any],
    *,
    raw_manifest: dict[str, Any] | None,
    raw_root: Path | None,
    raw_cache: Path,
    pair_keys: set[tuple[str, str]] | None = None,
) -> list[tuple[dict[str, Any], Path]]:
    available_keys = {
        (pair["environment"], pair["difficulty"])
        for pair in source_manifest["archive_pairs"]
    }
    if pair_keys is not None:
        unexpected = pair_keys - available_keys
        if unexpected:
            raise ValueError(
                f"unexpected TartanAir archive pairs: {sorted(unexpected)}"
            )
    selected_pairs = [
        pair
        for pair in source_manifest["archive_pairs"]
        if pair_keys is None or (pair["environment"], pair["difficulty"]) in pair_keys
    ]
    raw_objects = _raw_object_map(raw_manifest)
    if raw_root is not None:
        return [
            (
                (
                    {
                        **pair,
                        "raw": {
                            role: raw_objects[pair[role]["path"]]
                            for role in ("image", "depth")
                        },
                    }
                    if raw_manifest is not None
                    else pair
                ),
                _local_pair(raw_root, pair["environment"], pair["difficulty"]),
            )
            for pair in selected_pairs
        ]
    if raw_manifest is None:
        raise ValueError("formal source materialization requires --raw-manifest")
    import boto3

    client = boto3.client("s3", region_name="us-east-2")
    materialized: list[tuple[dict[str, Any], Path]] = []
    for pair in selected_pairs:
        enriched = {
            **pair,
            "raw": {
                role: raw_objects[pair[role]["path"]] for role in ("image", "depth")
            },
        }
        image_archive = _download_raw_object(
            pair["image"],
            enriched["raw"]["image"],
            raw_cache=raw_cache,
            client=client,
        )
        depth_archive = _download_raw_object(
            pair["depth"],
            enriched["raw"]["depth"],
            raw_cache=raw_cache,
            client=client,
        )
        materialized.append(
            (
                enriched,
                _extracted_pair(pair, image_archive, depth_archive, raw_cache),
            )
        )
    return materialized


def cleanup_materialized_sources(
    sources: list[tuple[dict[str, Any], Path]],
    *,
    raw_cache: Path,
    prune_archives: bool,
) -> None:
    """Remove only verified pipeline-owned extraction/archive cache paths."""
    extraction_root = (raw_cache / "extracted").resolve()
    archive_root = (raw_cache / "archives").resolve()
    for pair, pair_root in sources:
        resolved_pair = pair_root.resolve()
        try:
            digest_root = resolved_pair.parents[1]
        except IndexError as error:
            raise ValueError(f"unsafe extraction path: {pair_root}") from error
        if digest_root.parent != extraction_root:
            raise ValueError(f"refusing to prune non-cache extraction: {pair_root}")
        if digest_root.exists():
            shutil.rmtree(digest_root)
        if not prune_archives:
            continue
        for role in ("image", "depth"):
            archive = (archive_root / f"{pair[role]['sha256']}.zip").resolve()
            if archive.parent != archive_root:
                raise ValueError(f"refusing to prune non-cache archive: {archive}")
            archive.unlink(missing_ok=True)


def _frame_map(directory: Path, pattern: re.Pattern[str]) -> dict[int, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"missing TartanAir modality directory: {directory}")
    result: dict[int, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        frame_id = int(match.group(1))
        if frame_id in result:
            raise ValueError(f"duplicate TartanAir frame ID: {path}")
        result[frame_id] = path
    return result


def _validate_trajectory(
    pair_root: Path,
    row: dict[str, Any],
) -> tuple[Path, list[int], dict[int, Path], dict[int, Path]]:
    trajectory_root = pair_root / row["trajectory"]
    images = _frame_map(trajectory_root / "image_left", IMAGE_NAME)
    depths = _frame_map(trajectory_root / "depth_left", DEPTH_NAME)
    if images.keys() != depths.keys():
        raise ValueError(f"RGB/depth frame IDs differ: {trajectory_root}")
    frame_ids = sorted(images)
    expected_ids = list(range(row["first_frame"], row["last_frame"] + 1))
    if frame_ids != expected_ids or len(frame_ids) != row["frame_count"]:
        raise ValueError(f"trajectory frame index differs: {trajectory_root}")
    digest = hashlib.sha256(
        "\n".join(f"{frame_id:06d}" for frame_id in frame_ids).encode()
    ).hexdigest()
    if digest != row["frame_id_sha256"]:
        raise ValueError(f"trajectory frame ID digest differs: {trajectory_root}")
    return trajectory_root, frame_ids, images, depths


def discover_candidates(
    sources: list[tuple[dict[str, Any], Path]],
    config: dict[str, Any],
    source_index: dict[str, Any],
    quality_screen: dict[str, Any],
    *,
    candidate_indices: set[int] | None = None,
) -> list[Candidate]:
    source_count = config["expected_source_candidate_count"]
    excluded = {row["index"] for row in quality_screen["excluded"]}
    retained = set(range(source_count)) - excluded
    if len(retained) != config["expected_candidate_count"]:
        raise ValueError("quality-screen exclusions differ from retained census")
    requested = (
        retained
        if candidate_indices is None
        else set(candidate_indices)
    )
    if any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or index >= source_count
        for index in requested
    ):
        raise ValueError("requested candidate index is outside the source population")
    if requested & excluded:
        raise ValueError("requested candidate index is explicitly quality-excluded")
    by_pair = {
        (pair["environment"], pair["difficulty"]): (pair, pair_root)
        for pair, pair_root in sources
    }
    candidates: list[Candidate] = []
    population_index = 0
    for row in source_index["trajectories"]:
        row_start = population_index
        row_stop = row_start + row["candidate_count"]
        selected_indices = sorted(
            index for index in requested if row_start <= index < row_stop
        )
        population_index = row_stop
        if not selected_indices:
            continue
        key = (row["environment"], row["difficulty"])
        if key not in by_pair:
            raise ValueError(
                f"selected TartanAir archive pair is not materialized: {key}"
            )
        pair, pair_root = by_pair[key]
        trajectory_root, frame_ids, images, depths = _validate_trajectory(
            pair_root,
            row,
        )
        observed_candidate_count = max(
            0,
            (len(frame_ids) - config["frames_per_sample"])
            // config["window_stride_frames"]
            + 1,
        )
        if observed_candidate_count != row["candidate_count"]:
            raise ValueError(f"trajectory candidate count differs: {trajectory_root}")
        for index in selected_indices:
            offset = (index - row_start) * config["window_stride_frames"]
            selected_frames = frame_ids[offset : offset + config["frames_per_sample"]]
            points = tuple(
                FramePoint(
                    frame_id=frame_id,
                    rgb_path=images[frame_id],
                    depth_path=depths[frame_id],
                )
                for frame_id in selected_frames
            )
            candidates.append(
                Candidate(
                    index=index,
                    environment=pair["environment"],
                    difficulty=pair["difficulty"],
                    trajectory=row["trajectory"],
                    source_pair=pair,
                    trajectory_root=trajectory_root,
                    offset=offset,
                    points=points,
                )
            )
    if population_index != source_count:
        raise ValueError(
            f"TartanAir source candidate count differs: {population_index} != "
            f"{source_count}"
        )
    if [candidate.index for candidate in candidates] != sorted(requested):
        raise ValueError("materialized candidates differ from requested global indices")
    return candidates


def candidate_plan_records(
    source_manifest: dict[str, Any],
    config: dict[str, Any],
    source_index: dict[str, Any],
    quality_screen: dict[str, Any],
) -> list[dict[str, Any]]:
    """Enumerate retained candidates while preserving original stable indexes."""
    pairs = {
        (pair["environment"], pair["difficulty"]): pair
        for pair in source_manifest["archive_pairs"]
    }
    records: list[dict[str, Any]] = []
    index = 0
    for row in source_index["trajectories"]:
        pair = pairs[(row["environment"], row["difficulty"])]
        for ordinal in range(row["candidate_count"]):
            offset = ordinal * config["window_stride_frames"]
            first_frame = row["first_frame"] + offset
            last_frame = first_frame + config["frames_per_sample"] - 1
            frame_ids = range(first_frame, last_frame + 1)
            payload = json.dumps(
                [
                    {
                        "frame_id": frame_id,
                        "rgb_path": f"{frame_id:06d}_left.png",
                        "depth_path": f"{frame_id:06d}_left_depth.npy",
                    }
                    for frame_id in frame_ids
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            records.append(
                {
                    "index": index,
                    "sample_id": f"{SAMPLE_PREFIX}{index:09d}",
                    "environment": row["environment"],
                    "difficulty": row["difficulty"],
                    "trajectory": row["trajectory"],
                    "source_id": (
                        f"{row['environment']}:{row['difficulty']}:"
                        f"{row['trajectory']}:{first_frame:06d}-{last_frame:06d}"
                    ),
                    "run_offset": offset,
                    "first_frame": first_frame,
                    "last_frame": last_frame,
                    "frames": config["frames_per_sample"],
                    "pair_manifest_sha256": hashlib.sha256(payload).hexdigest(),
                    "archives": {
                        role: {
                            key: pair[role][key] for key in ("path", "bytes", "sha256")
                        }
                        for role in ("image", "depth")
                    },
                }
            )
            index += 1
    if index != config["expected_source_candidate_count"]:
        raise ValueError(
            f"planned TartanAir source candidate count differs: {index} != "
            f"{config['expected_source_candidate_count']}"
        )
    exclusions = {row["index"]: row for row in quality_screen["excluded"]}
    for excluded_index, exclusion in exclusions.items():
        planned = records[excluded_index]
        if (
            planned["index"] != excluded_index
            or planned["sample_id"] != exclusion["sample_id"]
            or planned["source_id"] != exclusion["source_id"]
        ):
            raise ValueError(
                f"quality exclusion identity drift at candidate {excluded_index}"
            )
    retained = [row for row in records if row["index"] not in exclusions]
    if len(retained) != config["expected_candidate_count"]:
        raise ValueError("retained TartanAir candidate count differs")
    return retained


def pair_manifest_sha256(candidate: Candidate) -> str:
    rows = [
        {
            "frame_id": point.frame_id,
            "rgb_path": point.rgb_path.name,
            "depth_path": point.depth_path.name,
        }
        for point in candidate.points
    ]
    payload = json.dumps(
        rows,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def candidate_record(candidate: Candidate) -> dict[str, Any]:
    return {
        "index": candidate.index,
        "sample_id": candidate.sample_id,
        "environment": candidate.environment,
        "difficulty": candidate.difficulty,
        "trajectory": candidate.trajectory,
        "source_id": candidate.source_id,
        "run_offset": candidate.offset,
        "first_frame": candidate.points[0].frame_id,
        "last_frame": candidate.points[-1].frame_id,
        "frames": len(candidate.points),
        "pair_manifest_sha256": pair_manifest_sha256(candidate),
        "archives": {
            role: {
                key: candidate.source_pair[role][key]
                for key in ("path", "bytes", "sha256")
            }
            for role in ("image", "depth")
        },
    }
