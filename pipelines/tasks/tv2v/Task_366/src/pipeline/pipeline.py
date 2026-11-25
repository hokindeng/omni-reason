"""Deterministic InterHand2.6M RGB-to-hand-skeleton overlay pipeline."""

from __future__ import annotations

import codecs
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Iterable

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from PIL import Image, ImageDraw

from core import compute_sample_fingerprint, validate_metadata
from . import config as defaults


def plan_windows(n: int) -> list[tuple[int, int, str]]:
    """Apply the exact Owner-frozen 160/81/tail-overlap policy."""
    if n < defaults.MIN_FRAMES:
        return []
    if n <= 160:
        return [(0, n, "preserve")]
    windows = [(start, start + 81, "full") for start in range(0, n - 80, 81)]
    if windows[-1][1] < n:
        windows.append((n - 81, n, "tail_overlap"))
    return windows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten_valid(raw: Any) -> list[bool]:
    result = [bool(value[0] if isinstance(value, list) else value) for value in raw]
    if len(result) != 42:
        raise ValueError(f"expected 42 joint-valid flags, received {len(result)}")
    for hand, root in defaults.ROOT_JOINTS.items():
        if not result[root]:
            for joint_id in defaults.HAND_RANGES[hand]:
                result[joint_id] = False
    return result


def project_joint(
    world: Iterable[float],
    rotation: list[list[float]],
    camera_position: list[float],
    focal: list[float],
    principal_point: list[float],
) -> tuple[float, float, float]:
    """Official InterHand projection: camera = R @ (world - campos)."""
    delta = [float(value) - float(camera_position[index]) for index, value in enumerate(world)]
    camera = [
        sum(float(rotation[row][column]) * delta[column] for column in range(3))
        for row in range(3)
    ]
    if camera[2] <= 0:
        return math.nan, math.nan, camera[2]
    x = camera[0] / (camera[2] + 1e-8) * float(focal[0]) + float(principal_point[0])
    y = camera[1] / (camera[2] + 1e-8) * float(focal[1]) + float(principal_point[1])
    return x, y, camera[2]


def split_dense_runs(records: list[dict[str, Any]]) -> tuple[int, list[list[dict[str, Any]]]]:
    ordered = sorted(records, key=lambda item: (int(item["frame_idx"]), int(item["id"])))
    positive_steps = [
        int(right["frame_idx"]) - int(left["frame_idx"])
        for left, right in zip(ordered, ordered[1:])
        if int(right["frame_idx"]) > int(left["frame_idx"])
    ]
    nominal_step = Counter(positive_steps).most_common(1)[0][0] if positive_steps else 1
    runs: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for record in ordered:
        if current and int(record["frame_idx"]) - int(current[-1]["frame_idx"]) != nominal_step:
            runs.append(current)
            current = []
        current.append(record)
    if current:
        runs.append(current)
    return nominal_step, runs


@dataclass(frozen=True)
class SampleSpec:
    candidate_index: int
    label: str
    split: str
    capture: int
    sequence: str
    camera: str
    selector: str = "first"
    run_index: int | None = None
    window_index: int | None = None

    @classmethod
    def from_dict(cls, item: dict[str, Any], fallback_index: int) -> "SampleSpec":
        return cls(
            candidate_index=int(item.get("candidate_index", fallback_index)),
            label=str(item.get("label", f"candidate-{fallback_index:09d}")),
            split=str(item["split"]),
            capture=int(item["capture"]),
            sequence=str(item["sequence"]),
            camera=str(item["camera"]),
            selector=str(item.get("selector", "first")),
            run_index=int(item["run_index"]) if item.get("run_index") is not None else None,
            window_index=(
                int(item["window_index"]) if item.get("window_index") is not None else None
            ),
        )

    @property
    def group_key(self) -> tuple[int, str, str]:
        return self.capture, self.sequence, self.camera


@dataclass
class SelectedWindow:
    spec: SampleSpec
    run_index: int
    nominal_step: int
    run: list[dict[str, Any]]
    all_windows: list[tuple[int, int, str]]
    window_index: int
    start: int
    end: int
    kind: str

    @property
    def frames(self) -> list[dict[str, Any]]:
        return self.run[self.start : self.end]

    @property
    def sample_id(self) -> str:
        return f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{self.spec.candidate_index:09d}"


def select_windows(
    specs: list[SampleSpec],
    groups: dict[tuple[int, str, str], list[dict[str, Any]]],
) -> list[SelectedWindow]:
    selected: list[SelectedWindow] = []
    for spec in specs:
        records = groups.get(spec.group_key, [])
        if not records:
            raise RuntimeError(f"no image records found for {spec.label}: {spec.group_key}")
        nominal_step, runs = split_dense_runs(records)
        run_index = (
            max(range(len(runs)), key=lambda index: len(runs[index]))
            if spec.run_index is None
            else spec.run_index
        )
        if run_index < 0 or run_index >= len(runs):
            raise IndexError(f"invalid run_index {run_index} for {spec.label}")
        run = runs[run_index]
        windows = plan_windows(len(run))
        if spec.window_index is not None:
            window_index = spec.window_index
        elif spec.selector == "first":
            window_index = 0
        elif spec.selector == "middle":
            window_index = len(windows) // 2
        elif spec.selector == "tail":
            window_index = len(windows) - 1
        else:
            raise ValueError(f"unsupported selector {spec.selector!r} for {spec.label}")
        if window_index < 0:
            window_index += len(windows)
        if window_index < 0 or window_index >= len(windows):
            raise IndexError(f"invalid window_index {window_index} for {spec.label}")
        start, end, kind = windows[window_index]
        selected.append(
            SelectedWindow(
                spec,
                run_index,
                nominal_step,
                run,
                windows,
                window_index,
                start,
                end,
                kind,
            )
        )
    return selected


def stream_coco_selected(
    source_path: Path,
    specs: list[SampleSpec],
) -> tuple[list[SelectedWindow], dict[int, dict[str, Any]]]:
    """Read the COCO image and annotation arrays in one sequential pass."""
    wanted_groups = {spec.group_key for spec in specs}
    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    selected: list[SelectedWindow] | None = None
    wanted_image_ids: set[int] = set()
    annotations: dict[int, dict[str, Any]] = {}
    utf8 = codecs.getincrementaldecoder("utf-8")()
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    state = "find_images"
    markers = {"find_images": '"images": [', "find_annotations": '"annotations": ['}

    def finish_images() -> None:
        nonlocal selected, wanted_image_ids
        selected = select_windows(specs, groups)
        wanted_image_ids = {int(frame["id"]) for window in selected for frame in window.frames}

    with source_path.open("rb") as body:
        while True:
            raw = body.read(8 * 1024 * 1024)
            buffer += utf8.decode(raw, final=not raw)
            while True:
                if state in markers:
                    marker = markers[state]
                    marker_at = buffer.find(marker, position)
                    if marker_at < 0:
                        keep = max(len(marker) + 8, 64)
                        if len(buffer) > keep:
                            buffer = buffer[-keep:]
                        position = 0
                        break
                    position = marker_at + len(marker)
                    state = "in_images" if state == "find_images" else "in_annotations"
                while position < len(buffer) and buffer[position] in " \r\n\t,":
                    position += 1
                if position >= len(buffer):
                    break
                if buffer[position] == "]":
                    position += 1
                    if state == "in_images":
                        finish_images()
                        state = "find_annotations"
                        continue
                    state = "done"
                    break
                try:
                    record, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    break
                position = end
                if state == "in_images":
                    key = (int(record["capture"]), str(record["seq_name"]), str(record["camera"]))
                    if key in wanted_groups:
                        groups[key].append(record)
                elif state == "in_annotations" and int(record["image_id"]) in wanted_image_ids:
                    annotations[int(record["image_id"])] = record
            if state == "done":
                break
            if position:
                buffer = buffer[position:]
                position = 0
            if not raw:
                break
    if selected is None:
        raise RuntimeError(f"images array did not complete in {source_path}")
    missing = wanted_image_ids - annotations.keys()
    if missing:
        raise RuntimeError(f"missing {len(missing)} selected annotations; first={sorted(missing)[:8]}")
    return selected, annotations


def object_identity(s3: Any, bucket: str, key: str) -> dict[str, Any]:
    head = s3.head_object(Bucket=bucket, Key=key)
    return {
        "uri": f"s3://{bucket}/{key}",
        "version_id": head.get("VersionId"),
        "etag": str(head.get("ETag", "")).strip('"'),
        "bytes": int(head["ContentLength"]),
        "sha256": head.get("Metadata", {}).get("source-member-sha256"),
    }


def ensure_cached_object(
    s3: Any,
    bucket: str,
    key: str,
    cache_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    identity = object_identity(s3, bucket, key)
    token = identity.get("version_id") or identity["etag"]
    cache_path = cache_dir / f"{Path(key).name}.{token}"
    if not cache_path.exists() or cache_path.stat().st_size != identity["bytes"]:
        partial = cache_path.with_suffix(cache_path.suffix + ".partial")
        extra_args = (
            {"VersionId": identity["version_id"]}
            if identity.get("version_id")
            else None
        )
        if extra_args:
            s3.download_file(bucket, key, str(partial), ExtraArgs=extra_args)
        else:
            s3.download_file(bucket, key, str(partial))
        if partial.stat().st_size != identity["bytes"]:
            raise RuntimeError(f"cached object length mismatch for s3://{bucket}/{key}")
        if identity.get("sha256") and sha256_file(partial) != identity["sha256"]:
            raise RuntimeError(f"cached object SHA-256 mismatch for s3://{bucket}/{key}")
        if not identity.get("version_id") and object_identity(s3, bucket, key) != identity:
            raise RuntimeError(f"unversioned source changed during download: s3://{bucket}/{key}")
        partial.replace(cache_path)
    elif identity.get("sha256") and sha256_file(cache_path) != identity["sha256"]:
        raise RuntimeError(f"cached object SHA-256 mismatch for s3://{bucket}/{key}")
    return cache_path, identity


def load_json_object(
    s3: Any,
    bucket: str,
    key: str,
    cache_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    path, identity = ensure_cached_object(s3, bucket, key, cache_dir)
    return json.loads(path.read_text(encoding="utf-8")), identity


def load_skeleton(
    s3: Any,
    bucket: str,
    key: str,
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path, identity = ensure_cached_object(s3, bucket, key, cache_dir)
    skeleton: list[dict[str, Any]] = [{} for _ in range(42)]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, joint_id, parent_id = line.split()
        skeleton[int(joint_id)] = {"name": name, "parent_id": int(parent_id)}
    if any("parent_id" not in item for item in skeleton):
        raise RuntimeError("official skeleton.txt did not define all 42 joints")
    return skeleton, identity


def discover_batch_prefixes(s3: Any, bucket: str, image_prefix: str) -> list[str]:
    prefixes: list[str] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {
            "Bucket": bucket,
            "Prefix": image_prefix.rstrip("/") + "/",
            "Delimiter": "/",
        }
        if token:
            kwargs["ContinuationToken"] = token
        result = s3.list_objects_v2(**kwargs)
        prefixes.extend(item["Prefix"] for item in result.get("CommonPrefixes", []))
        if not result.get("IsTruncated"):
            break
        token = result["NextContinuationToken"]
    if not prefixes:
        raise RuntimeError(f"no extracted image batches under s3://{bucket}/{image_prefix}")
    return sorted(prefixes)


def resolve_group_image_keys(
    s3: Any,
    bucket: str,
    batch_prefixes: list[str],
    split: str,
    frames: list[dict[str, Any]],
) -> list[str]:
    first_relative = str(frames[0]["file_name"])
    chosen: str | None = None
    for prefix in batch_prefixes:
        candidate = f"{prefix}images/{split}/{first_relative}"
        try:
            s3.head_object(Bucket=bucket, Key=candidate)
        except ClientError as error:
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status in (403, 404):
                continue
            raise
        chosen = prefix
        break
    if chosen is None:
        raise FileNotFoundError(f"selected JPEG is not extracted: {split}/{first_relative}")
    return [f"{chosen}images/{split}/{frame['file_name']}" for frame in frames]


def download_frame(s3: Any, bucket: str, key: str, destination: Path) -> dict[str, Any]:
    """Download one immutable JPEG through boto3's retrying transfer manager."""
    identity = object_identity(s3, bucket, key)
    extra_args = (
        {"VersionId": identity["version_id"]}
        if identity.get("version_id")
        else None
    )
    partial = destination.with_suffix(destination.suffix + ".partial")
    if extra_args:
        s3.download_file(bucket, key, str(partial), ExtraArgs=extra_args)
    else:
        s3.download_file(bucket, key, str(partial))
    if partial.stat().st_size != identity["bytes"]:
        raise RuntimeError(f"downloaded JPEG length mismatch for s3://{bucket}/{key}")
    partial.replace(destination)
    return {
        **identity,
        "sha256": sha256_file(destination),
    }


def project_frame_joints(
    joint_record: dict[str, Any],
    annotation: dict[str, Any],
    camera_record: dict[str, Any],
) -> tuple[list[tuple[float, float] | None], list[bool]]:
    valid = flatten_valid(annotation.get("joint_valid", joint_record.get("joint_valid")))
    points: list[tuple[float, float] | None] = []
    for joint_id, world in enumerate(joint_record["world_coord"]):
        x, y, depth = project_joint(
            world,
            camera_record["rotation"],
            camera_record["position"],
            camera_record["focal"],
            camera_record["principal_point"],
        )
        if not valid[joint_id] or depth <= 0 or not math.isfinite(x) or not math.isfinite(y):
            valid[joint_id] = False
            points.append(None)
        else:
            points.append((x, y))
    return points, valid


def render_overlay(
    image: Image.Image,
    points: list[tuple[float, float] | None],
    valid: list[bool],
    skeleton: list[dict[str, Any]],
) -> Image.Image:
    scale = 4
    overlay = Image.new("RGBA", (image.width * scale, image.height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    # Keep the original engineering renderer's global layer order: every bone
    # is painted before any joint marker.  This matters where the two hands
    # overlap and is part of the deterministic target-video contract.
    for hand, joint_range in defaults.HAND_RANGES.items():
        color = defaults.RIGHT_COLOR if hand == "right" else defaults.LEFT_COLOR
        for joint_id in joint_range:
            parent_id = int(skeleton[joint_id]["parent_id"])
            if parent_id < 0 or parent_id not in joint_range:
                continue
            if valid[joint_id] and valid[parent_id] and points[joint_id] and points[parent_id]:
                segment = [
                    (points[joint_id][0] * scale, points[joint_id][1] * scale),
                    (points[parent_id][0] * scale, points[parent_id][1] * scale),
                ]
                draw.line(segment, fill=(8, 12, 18, 185), width=5 * scale)
                draw.line(segment, fill=color, width=2 * scale)
    for hand, joint_range in defaults.HAND_RANGES.items():
        color = defaults.RIGHT_COLOR if hand == "right" else defaults.LEFT_COLOR
        for joint_id in joint_range:
            if not valid[joint_id] or not points[joint_id]:
                continue
            x, y = points[joint_id][0] * scale, points[joint_id][1] * scale
            outer, inner = 4 * scale, 2.6 * scale
            draw.ellipse((x - outer, y - outer, x + outer, y + outer), fill=(8, 12, 18, 190))
            draw.ellipse((x - inner, y - inner, x + inner, y + inner), fill=color)
    overlay = overlay.resize(image.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def encode_video(ffmpeg: str, pattern: Path, output: Path) -> None:
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(defaults.FPS),
            "-start_number",
            "0",
            "-i",
            str(pattern),
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
            str(output),
        ],
        check=True,
    )


def probe_video(ffprobe: str, path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    rate_numerator, rate_denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "codec": stream["codec_name"],
        "pixel_format": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": rate_numerator / rate_denominator,
        "num_frames": int(stream["nb_read_frames"]),
        "duration_seconds": float(payload["format"]["duration"]),
    }


def build_camera_record(cameras: dict[str, Any], capture: int, camera: str) -> dict[str, Any]:
    record = cameras[str(capture)]
    return {
        "position": record["campos"][str(camera)],
        "rotation": record["camrot"][str(camera)],
        "focal": record["focal"][str(camera)],
        "principal_point": record["princpt"][str(camera)],
    }


def validate_sample(sample_dir: Path, expected_commit: str, ffprobe: str) -> dict[str, Any]:
    expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    actual = {path.name for path in sample_dir.iterdir() if not path.name.startswith(".")}
    if actual != expected:
        raise ValueError(f"invalid four-file package at {sample_dir}: {sorted(actual)}")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != defaults.PROMPT + "\n":
        raise ValueError(f"prompt mismatch at {sample_dir}")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    probes = {
        role: probe_video(ffprobe, sample_dir / f"{role}_video.mp4")
        for role in ("input", "target")
    }
    for role, probe in probes.items():
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if declared[field] != probe[field]:
                raise ValueError(f"{role} {field} mismatch at {sample_dir}")
        if abs(float(declared["fps"]) - float(probe["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch at {sample_dir}")
        if probe["codec"] != "h264" or probe["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} encoding mismatch at {sample_dir}")
    for field in ("width", "height", "fps", "num_frames", "duration_seconds"):
        if abs(float(probes["input"][field]) - float(probes["target"][field])) > 1e-6:
            raise ValueError(f"Input/Target {field} mismatch at {sample_dir}")
    return metadata


class TaskPipeline:
    """Render a frozen risk selection without mutating source or existing samples."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.output_root = Path(config["output_root"])
        self.cache_dir = Path(config["cache_dir"])
        self.selection_file = Path(config["selection_file"])
        self.pipeline_commit = str(config["pipeline_commit"])
        self.ffmpeg = str(config["ffmpeg"])
        self.ffprobe = str(config["ffprobe"])
        self.workers = int(config.get("workers", 12))
        self.bucket = str(config.get("bucket", defaults.DEFAULT_BUCKET))
        self.root_prefix = str(config.get("root_prefix", defaults.DEFAULT_ROOT_PREFIX)).rstrip("/")
        self.profile = config.get("profile")
        self.region = str(config.get("region", "us-east-2"))

    def _session(self) -> Any:
        return boto3.Session(profile_name=self.profile, region_name=self.region)

    def _load_specs(self) -> list[SampleSpec]:
        payload = json.loads(self.selection_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            from .inventory import validate_candidate_inventory, validate_candidate_selection

            if payload.get("schema_version") == "task366-candidate-selection/1":
                payload = validate_candidate_selection(payload)
            else:
                payload = validate_candidate_inventory(payload)
        if not isinstance(payload, list) or not payload:
            raise ValueError("selection file must be a non-empty JSON array")
        specs = [SampleSpec.from_dict(item, index) for index, item in enumerate(payload)]
        indexes = [spec.candidate_index for spec in specs]
        if len(indexes) != len(set(indexes)) or min(indexes) < 0:
            raise ValueError("candidate indexes must be unique nonnegative integers")
        return sorted(specs, key=lambda item: item.candidate_index)

    def _validate_selection_manifest(self, specs: list[SampleSpec]) -> None:
        """Seal command-invariant selection identity before any source work."""
        manifest = {
            "schema": "task366-local-selection/1",
            "task_id": defaults.TASK_ID,
            "task_name": defaults.TASK_NAME,
            "pipeline_version": defaults.PIPELINE_VERSION,
            "pipeline_commit": self.pipeline_commit,
            "selection_file_sha256": sha256_file(self.selection_file),
            "candidate_sample_ids": [
                f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{spec.candidate_index:09d}"
                for spec in specs
            ],
        }
        selection_payload = json.loads(self.selection_file.read_text(encoding="utf-8"))
        if isinstance(selection_payload, dict) and selection_payload.get(
            "schema_version"
        ) == "task366-candidate-selection/1":
            manifest["source_candidate_inventory_sha256"] = selection_payload[
                "source_inventory_sha256"
            ]
        manifest_path = self.output_root / "selection-manifest.json"
        encoded = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != encoded:
            raise FileExistsError(f"refusing mismatched selection manifest: {manifest_path}")
        if not manifest_path.exists():
            manifest_path.write_text(encoded, encoding="utf-8")

    def run(self) -> list[Path]:
        all_specs = self._load_specs()
        num_samples = self.config.get("num_samples")
        specs = all_specs[: int(num_samples)] if num_samples is not None else all_specs
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._validate_selection_manifest(all_specs)
        s3 = self._session().client(
            "s3",
            config=Config(
                connect_timeout=15,
                read_timeout=300,
                max_pool_connections=max(24, self.workers * 2),
                retries={"max_attempts": 10, "mode": "adaptive"},
            ),
        )
        by_split: dict[str, list[SampleSpec]] = defaultdict(list)
        for spec in specs:
            by_split[spec.split].append(spec)
        outputs: list[Path] = []
        for split in ("train", "val", "test"):
            if split in by_split:
                outputs.extend(self._process_split(s3, split, by_split[split]))
        return outputs

    def _process_split(
        self,
        s3: Any,
        split: str,
        specs: list[SampleSpec],
    ) -> list[Path]:
        annotation_prefix = f"{self.root_prefix}/annotations"
        data_key = f"{annotation_prefix}/machine_annot/InterHand2.6M_{split}_data.json"
        joint_key = f"{annotation_prefix}/machine_annot/InterHand2.6M_{split}_joint_3d.json"
        camera_key = f"{annotation_prefix}/machine_annot/InterHand2.6M_{split}_camera.json"
        skeleton_key = f"{annotation_prefix}/skeleton.txt"
        data_path, data_identity = ensure_cached_object(
            s3, self.bucket, data_key, self.cache_dir
        )
        selected, annotations = stream_coco_selected(data_path, specs)
        joints, joint_identity = load_json_object(
            s3, self.bucket, joint_key, self.cache_dir
        )
        cameras, camera_identity = load_json_object(
            s3, self.bucket, camera_key, self.cache_dir
        )
        skeleton, skeleton_identity = load_skeleton(
            s3, self.bucket, skeleton_key, self.cache_dir
        )
        source_annotations = {
            "coco_data": data_identity,
            "joint_3d": joint_identity,
            "camera": camera_identity,
            "skeleton": skeleton_identity,
        }
        batches = discover_batch_prefixes(s3, self.bucket, f"{self.root_prefix}/images")
        outputs: list[Path] = []
        for window in selected:
            outputs.append(
                self._render_window(
                    s3,
                    batches,
                    window,
                    annotations,
                    joints,
                    cameras,
                    skeleton,
                    source_annotations,
                )
            )
        return outputs

    def _render_window(
        self,
        s3: Any,
        batches: list[str],
        window: SelectedWindow,
        annotations: dict[int, dict[str, Any]],
        joints: dict[str, Any],
        cameras: dict[str, Any],
        skeleton: list[dict[str, Any]],
        source_annotations: dict[str, dict[str, Any]],
    ) -> Path:
        destination = self.output_root / window.sample_id
        if destination.exists():
            validate_sample(destination, self.pipeline_commit, self.ffprobe)
            return destination
        frames = window.frames
        image_keys = resolve_group_image_keys(
            s3, self.bucket, batches, window.spec.split, frames
        )
        camera_record = build_camera_record(cameras, window.spec.capture, window.spec.camera)
        with tempfile.TemporaryDirectory(prefix=f"{window.sample_id}-") as scratch_name:
            scratch = Path(scratch_name)
            receipts: list[dict[str, Any] | None] = [None] * len(frames)

            def fetch(index: int) -> tuple[int, dict[str, Any]]:
                return index, download_frame(
                    s3,
                    self.bucket,
                    image_keys[index],
                    scratch / f"source_{index:06d}.jpg",
                )

            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                futures = [executor.submit(fetch, index) for index in range(len(frames))]
                for future in as_completed(futures):
                    index, receipt = future.result()
                    receipts[index] = receipt
            for index, frame in enumerate(frames):
                with Image.open(scratch / f"source_{index:06d}.jpg") as opened:
                    image = opened.convert("RGB")
                image.save(scratch / f"input_{index:06d}.png", format="PNG", compress_level=6)
                joint_record = joints[str(window.spec.capture)][str(frame["frame_idx"])]
                points, valid = project_frame_joints(
                    joint_record,
                    annotations[int(frame["id"])],
                    camera_record,
                )
                render_overlay(image, points, valid, skeleton).save(
                    scratch / f"target_{index:06d}.png",
                    format="PNG",
                    compress_level=6,
                )
            input_path = scratch / "input_video.mp4"
            target_path = scratch / "target_video.mp4"
            encode_video(self.ffmpeg, scratch / "input_%06d.png", input_path)
            encode_video(self.ffmpeg, scratch / "target_%06d.png", target_path)
            input_probe = probe_video(self.ffprobe, input_path)
            target_probe = probe_video(self.ffprobe, target_path)
            for field in ("width", "height", "fps", "num_frames", "duration_seconds"):
                if abs(float(input_probe[field]) - float(target_probe[field])) > 1e-6:
                    raise RuntimeError(f"Input/Target {field} mismatch for {window.sample_id}")
            if input_probe["num_frames"] != len(frames):
                raise RuntimeError(f"decoded frame mismatch for {window.sample_id}")
            previous_end = window.all_windows[window.window_index - 1][1] if window.window_index else 0
            overlap = max(0, previous_end - window.start) if window.window_index else 0
            frame_records = []
            for frame, receipt in zip(frames, receipts):
                if receipt is None:
                    raise RuntimeError("missing source-frame receipt")
                frame_records.append(
                    {
                        "image_id": int(frame["id"]),
                        "annotation_id": int(annotations[int(frame["id"])]["id"]),
                        "frame_idx": int(frame["frame_idx"]),
                        "file_name": str(frame["file_name"]),
                        **receipt,
                    }
                )
            source_sample_id = (
                f"{window.spec.split}/Capture{window.spec.capture}/"
                f"{window.spec.sequence}/{window.spec.camera}/run-{window.run_index}/"
                f"frames-{frames[0]['frame_idx']}-{frames[-1]['frame_idx']}"
            )
            optional = {
                "capture": window.spec.capture,
                "subject": frames[0].get("subject"),
                "sequence": window.spec.sequence,
                "camera": window.spec.camera,
                "correlation_group": (
                    f"{window.spec.split}/Capture{window.spec.capture}/{window.spec.sequence}"
                ),
                "selection_label": window.spec.label,
                "dense_run": {
                    "run_index": window.run_index,
                    "nominal_frame_idx_step": window.nominal_step,
                    "length": len(window.run),
                    "first_frame_idx": int(window.run[0]["frame_idx"]),
                    "last_frame_idx": int(window.run[-1]["frame_idx"]),
                },
                "window": {
                    "ordinal_zero_based": window.window_index,
                    "count_in_run": len(window.all_windows),
                    "start_in_run_inclusive": window.start,
                    "end_in_run_exclusive": window.end,
                    "kind": window.kind,
                    "overlap_with_previous_frames": overlap,
                    "frame_count": len(frames),
                    "first_frame_idx": int(frames[0]["frame_idx"]),
                    "last_frame_idx": int(frames[-1]["frame_idx"]),
                },
                "rendering": {
                    "renderer_revision": defaults.RENDERER_REVISION,
                    "projection": "camera=camrot@(world-campos); pixel=camera_xy/camera_z*focal+princpt",
                    "topology": "official skeleton.txt",
                    "right_hand_rgba": list(defaults.RIGHT_COLOR),
                    "left_hand_rgba": list(defaults.LEFT_COLOR),
                    "antialias_scale": 4,
                },
                "source_annotations": source_annotations,
                "source_frames": frame_records,
            }
            metadata: dict[str, Any] = {
                "schema_version": "1.2",
                "sample_id": window.sample_id,
                "task": {
                    "id": defaults.TASK_ID,
                    "name": defaults.TASK_NAME,
                    "modality": "v2v",
                },
                "source": {
                    "dataset": defaults.DATASET_NAME,
                    "split": window.spec.split,
                    "sample_id": source_sample_id,
                    "uri": defaults.CANONICAL_RAW_URI,
                },
                "media": {
                    "input": {
                        "file": "input_video.mp4",
                        "width": input_probe["width"],
                        "height": input_probe["height"],
                        "fps": input_probe["fps"],
                        "num_frames": input_probe["num_frames"],
                    },
                    "target": {
                        "file": "target_video.mp4",
                        "width": target_probe["width"],
                        "height": target_probe["height"],
                        "fps": target_probe["fps"],
                        "num_frames": target_probe["num_frames"],
                    },
                },
                "pipeline": {
                    "name": defaults.TASK_NAME,
                    "version": defaults.PIPELINE_VERSION,
                    "commit": self.pipeline_commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            validate_metadata(
                metadata,
                sample_id=window.sample_id,
                expected_commit=self.pipeline_commit,
                require_1_2=True,
            )
            package = scratch / window.sample_id
            package.mkdir()
            shutil.move(str(input_path), package / "input_video.mp4")
            shutil.move(str(target_path), package / "target_video.mp4")
            (package / "prompt.txt").write_text(defaults.PROMPT + "\n", encoding="utf-8")
            (package / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            validate_sample(package, self.pipeline_commit, self.ffprobe)
            package.replace(destination)
        return destination
