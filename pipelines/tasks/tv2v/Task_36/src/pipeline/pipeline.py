"""Task_36 paired visible-to-thermal Raw-to-Final pipeline."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import boto3
import cv2
import numpy as np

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
from .privacy import make_validation_proxy
from .s3_tar import S3IndexedTar
from .s3_zip import reader_for_uri


@dataclass(frozen=True)
class Candidate:
    dataset: str
    split: str
    source_id: str
    input_members: tuple[str, ...]
    target_members: tuple[str, ...]
    fps: int = defaults.FPS
    lighting: str | None = None


def _chunks(values: list, size: int, minimum: int):
    for start in range(0, len(values), size):
        chunk = values[start:start + size]
        if len(chunk) >= minimum:
            yield chunk


def _unique_members(names: list[str], marker: str) -> dict[str, str]:
    indexed: dict[str, str] = {}
    for name in names:
        if marker not in name or "/data/" not in name or not name.lower().endswith(".jpg"):
            continue
        basename = PurePosixPath(name).name
        if basename in indexed:
            raise ValueError(f"ambiguous FLIR archive basename: {basename}")
        indexed[basename] = name
    return indexed


def _contiguous_runs(pairs: list[tuple[int, str, str]]) -> list[list[tuple[int, str, str]]]:
    """Split sorted pairs so a generated video never crosses a source frame-number gap."""
    runs: list[list[tuple[int, str, str]]] = []
    for pair in pairs:
        if not runs or pair[0] != runs[-1][-1][0] + 1:
            runs.append([pair])
        else:
            runs[-1].append(pair)
    return runs


def enumerate_flir(archive: zipfile.ZipFile) -> list[Candidate]:
    names = [info.filename for info in archive.infolist() if not info.is_dir()]
    rgb = _unique_members(names, "/video_rgb_")
    thermal = _unique_members(names, "/video_thermal_")
    mapping = json.loads(archive.read("rgb_to_thermal_vid_map.json"))
    if len(mapping) != len(set(mapping.values())):
        raise ValueError("FLIR mapping is not one-to-one")
    groups: dict[tuple[str, str], list[tuple[int, str, str]]] = defaultdict(list)
    pattern = re.compile(r"^video-([^-]+)-frame-(\d+)-")
    for rgb_name, thermal_name in mapping.items():
        if rgb_name not in rgb or thermal_name not in thermal:
            raise ValueError(f"FLIR mapping member missing: {rgb_name} -> {thermal_name}")
        match = pattern.match(rgb_name)
        if not match:
            raise ValueError(f"unparseable FLIR RGB mapping name: {rgb_name}")
        split = "train" if "_train/" in rgb[rgb_name] else "test"
        groups[(split, match.group(1))].append(
            (int(match.group(2)), rgb[rgb_name], thermal[thermal_name])
        )
    candidates = []
    for (split, video_id), pairs in sorted(groups.items()):
        pairs.sort(key=lambda value: (value[0], value[1], value[2]))
        if any(current[0] == previous[0] for previous, current in zip(pairs, pairs[1:])):
            raise ValueError(f"duplicate FLIR frame number in video {video_id}")
        for run_number, run_pairs in enumerate(_contiguous_runs(pairs)):
            for window_number, chunk in enumerate(
                    _chunks(run_pairs, defaults.WINDOW_SIZE, defaults.MIN_FRAMES)):
                candidates.append(Candidate(
                    "FLIR_ADAS_v2", split,
                    f"{video_id}:run-{run_number:04d}:window-{window_number:04d}",
                    tuple(value[1] for value in chunk),
                    tuple(value[2] for value in chunk),
                ))
    return candidates


def enumerate_kaist(archive: S3IndexedTar) -> list[Candidate]:
    """Enumerate same-ID visible/LWIR pairs in source sequence order."""
    split_by_frame: dict[str, str] = {}
    for split, manifest_name in (
        ("train", defaults.KAIST_TRAIN_MANIFEST),
        ("test", defaults.KAIST_TEST_MANIFEST),
    ):
        manifest_lines = archive.read(manifest_name).decode("utf-8").splitlines()
        for value in manifest_lines:
            if not re.fullmatch(r"set\d{2}/V\d{3}/I\d{5}", value):
                raise ValueError(f"unparseable KAIST {split} manifest entry: {value!r}")
            if value in split_by_frame:
                raise ValueError(f"duplicate KAIST split manifest entry: {value}")
            split_by_frame[value] = split
    pattern = re.compile(
        r"^kaist-cvpr15/images/(set\d{2})/(V\d{3})/"
        r"(visible|lwir)/(I(\d{5}))\.jpg$"
    )
    paired: dict[tuple[str, str, int], dict[str, str]] = defaultdict(dict)
    for name in archive.names():
        match = pattern.fullmatch(name)
        if not match:
            continue
        set_id, sequence_id, modality, _, frame_text = match.groups()
        key = (set_id, sequence_id, int(frame_text))
        if modality in paired[key]:
            raise ValueError(f"duplicate KAIST {modality} frame: {name}")
        paired[key][modality] = name
    if not paired:
        raise ValueError("KAIST tar index contains no visible/LWIR image pairs")
    incomplete = [key for key, values in paired.items() if set(values) != {"visible", "lwir"}]
    if incomplete:
        raise ValueError(
            f"KAIST visible/LWIR pairing is incomplete for {len(incomplete)} frame(s)"
        )
    observed_frame_ids = {
        f"{set_id}/{sequence_id}/I{frame_number:05d}"
        for set_id, sequence_id, frame_number in paired
    }
    if observed_frame_ids != set(split_by_frame):
        raise ValueError(
            "KAIST official train/test manifests do not exactly cover the paired image set"
        )
    groups: dict[tuple[str, str, str], list[tuple[int, str, str]]] = defaultdict(list)
    for (set_id, sequence_id, frame_number), values in paired.items():
        frame_id = f"{set_id}/{sequence_id}/I{frame_number:05d}"
        groups[(split_by_frame[frame_id], set_id, sequence_id)].append(
            (frame_number, values["visible"], values["lwir"])
        )
    candidates = []
    for (split, set_id, sequence_id), pairs in sorted(
        groups.items(), key=lambda item: (item[0][1], item[0][2], item[0][0])
    ):
        set_number = int(set_id.removeprefix("set"))
        if set_number > 11:
            raise ValueError(f"unsupported KAIST set outside set00-set11: {set_id}")
        lighting = "day" if set_number in {0, 1, 2, 6, 7, 8} else "night"
        pairs.sort(key=lambda value: (value[0], value[1], value[2]))
        if any(current[0] == previous[0] for previous, current in zip(pairs, pairs[1:])):
            raise ValueError(f"duplicate KAIST frame number in {set_id}/{sequence_id}")
        for run_number, run_pairs in enumerate(_contiguous_runs(pairs)):
            for window_number, chunk in enumerate(
                _chunks(run_pairs, defaults.WINDOW_SIZE, defaults.MIN_FRAMES)
            ):
                candidates.append(
                    Candidate(
                        defaults.KAIST_DATASET,
                        split,
                        (
                            f"{set_id}/{sequence_id}:run-{run_number:04d}:"
                            f"window-{window_number:04d}"
                        ),
                        tuple(value[1] for value in chunk),
                        tuple(value[2] for value in chunk),
                        defaults.KAIST_FPS,
                        lighting,
                    )
                )
    return candidates


def decode_image(payload: bytes, *, thermal: bool) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("cannot decode archived image")
    if image.dtype != np.uint8:
        max_value = float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 1.0
        image = np.clip(image.astype(np.float32) * (255.0 / max_value), 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if thermal and image.shape[2] != 3:
        raise ValueError("unsupported thermal image channels")
    return image


def letterbox(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(defaults.WIDTH / width, defaults.HEIGHT / height)
    resized = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    canvas = np.zeros((defaults.HEIGHT, defaults.WIDTH, 3), dtype=np.uint8)
    y = (defaults.HEIGHT - resized.shape[0]) // 2
    x = (defaults.WIDTH - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def render_candidate(archive: zipfile.ZipFile, candidate: Candidate,
                     input_path: Path, target_path: Path) -> tuple[dict, dict]:
    payloads = None
    if hasattr(archive, "read_many"):
        payloads = archive.read_many(candidate.input_members + candidate.target_members)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    input_writer = cv2.VideoWriter(str(input_path), fourcc, candidate.fps,
                                   (defaults.WIDTH, defaults.HEIGHT))
    target_writer = cv2.VideoWriter(str(target_path), fourcc, candidate.fps,
                                    (defaults.WIDTH, defaults.HEIGHT))
    if not input_writer.isOpened() or not target_writer.isOpened():
        input_writer.release()
        target_writer.release()
        raise RuntimeError("failed to initialize MP4 writers")
    try:
        for input_member, target_member in zip(
            candidate.input_members, candidate.target_members
        ):
            visible_payload = (
                payloads[input_member] if payloads is not None else archive.read(input_member)
            )
            thermal_payload = (
                payloads[target_member] if payloads is not None else archive.read(target_member)
            )
            visible_source = decode_image(visible_payload, thermal=False)
            thermal_source = decode_image(thermal_payload, thermal=True)
            if candidate.dataset == defaults.KAIST_DATASET and (
                visible_source.shape[:2] != (512, 640)
                or thermal_source.shape[:2] != (512, 640)
            ):
                raise ValueError("KAIST paired source geometry must be 640x512")
            visible = letterbox(visible_source)
            thermal = letterbox(thermal_source)
            input_writer.write(visible)
            target_writer.write(thermal)
    finally:
        input_writer.release()
        target_writer.release()
    return video_metadata(input_path), video_metadata(target_path)


def validate_task_sample(sample_dir: Path, *, expected_commit: str) -> None:
    validate_sample(
        sample_dir,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    input_media = video_metadata(Path(sample_dir) / "input_video.mp4")
    target_media = video_metadata(Path(sample_dir) / "target_video.mp4")
    if input_media != target_media:
        raise ValueError("Task_36 visible and thermal videos must be frame-aligned")


def pair_digest(candidate: Candidate) -> str:
    payload = json.dumps(
        {"input": candidate.input_members, "target": candidate.target_members},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_static_exclusions() -> dict[int, dict]:
    payload = defaults.STATIC_EXCLUSION_PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest() != defaults.STATIC_EXCLUSION_SHA256:
        raise ValueError("Task 36 static-motion exclusion manifest digest differs")
    manifest = json.loads(payload)
    if manifest.get("schema_version") != "task36-static-motion-exclusions/1":
        raise ValueError("Task 36 static-motion exclusion manifest schema differs")
    entries = manifest.get("exclusions")
    if not isinstance(entries, list) or len(entries) != int(
        manifest.get("excluded_static_count", -1)
    ):
        raise ValueError("Task 36 static-motion exclusions are incomplete")
    exclusions: dict[int, dict] = {}
    source_keys: set[tuple[str, str]] = set()
    for entry in entries:
        index = entry.get("pre_filter_candidate_index")
        dataset = entry.get("dataset")
        source_id = entry.get("source_id")
        if (
            not isinstance(index, int)
            or index < 0
            or index in exclusions
            or not isinstance(dataset, str)
            or not dataset
            or not isinstance(source_id, str)
            or not source_id
            or (dataset, source_id) in source_keys
        ):
            raise ValueError("Task 36 static-motion exclusion identity is invalid")
        exclusions[index] = entry
        source_keys.add((dataset, source_id))
    return exclusions


class TaskPipeline:
    def __init__(self, config: dict | None = None):
        values = config or {}
        self.commit = resolve_clean_commit(self._repository_root())
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.num_samples = values.get("num_samples")
        self.local_only = bool(values.get("local_only", False))
        self.redacted_proxy = bool(values.get("redacted_proxy", False))
        selection_file = values.get("selection_file")
        self.selection = self._load_selection(Path(selection_file)) if selection_file else None
        self.validation_s3_uri = values.get("validation_s3_uri")
        self.final_s3_uri = values.get("final_s3_uri")
        if sum(bool(value) for value in (self.local_only, self.validation_s3_uri, self.final_s3_uri)) != 1:
            raise RuntimeError(
                "use exactly one of local_only, an exact Gate B validation URI, or the canonical Final URI"
            )
        if self.validation_s3_uri:
            self._validate_validation_uri(str(self.validation_s3_uri))
            if not self.redacted_proxy:
                raise RuntimeError(
                    "Gate B Validation requires --redacted-proxy for public common-HTML review"
                )
        if self.final_s3_uri:
            self._validate_final_uri(str(self.final_s3_uri))
            if self.redacted_proxy:
                raise RuntimeError("Final generation cannot use --redacted-proxy")
        self.s3 = boto3.client("s3", region_name="us-east-2")

    @staticmethod
    def _repository_root() -> Path:
        for parent in Path(__file__).resolve().parents:
            if (parent / ".git").exists():
                return parent
        raise RuntimeError("Task 36 must run from a Git checkout")

    @classmethod
    def _head_sha(cls) -> str:
        return resolve_clean_commit(cls._repository_root())

    @classmethod
    def _validate_validation_uri(cls, uri: str) -> None:
        normalized = uri.rstrip("/")
        pattern = rf"{re.escape(defaults.VALIDATION_ROOT)}/([0-9a-f]{{64}})/gate-b"
        if not re.fullmatch(pattern, normalized):
            raise ValueError(
                "validation URI must be the Task 36 content-addressed "
                f"{defaults.VALIDATION_ROOT}/<generation-run-id>/gate-b/ prefix"
            )

    @classmethod
    def _validate_final_uri(cls, uri: str) -> None:
        normalized = uri.rstrip("/")
        if normalized != defaults.FINAL_ROOT:
            raise ValueError(
                "Final URI must be the exact canonical Task 36 prefix "
                f"{defaults.FINAL_ROOT}/"
            )

    @staticmethod
    def _load_selection(path: Path) -> dict[int, dict]:
        values = json.loads(path.read_text(encoding="utf-8"))
        entries = values.get("candidates")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Gate B selection must contain non-empty candidates")
        result: dict[int, dict] = {}
        for entry in entries:
            index = entry.get("candidate_index")
            if not isinstance(index, int) or index < 0 or index in result:
                raise ValueError("Gate B selection candidate_index values must be unique nonnegative integers")
            result[index] = entry
        return result

    def run(self) -> list[str]:
        outputs: list[str] = []
        emitted_selection: set[int] = set()
        self.output_root.mkdir(parents=True, exist_ok=True)
        sample_index = 0
        publish_uri = str(self.validation_s3_uri or self.final_s3_uri) if (self.validation_s3_uri or self.final_s3_uri) else None
        with ExitStack() as resources:
            sources = []
            for _dataset, archive_key in defaults.ARCHIVES:
                archive_uri = f"s3://__OMNI_TV2V_BUCKET__/{archive_key}"
                archive = resources.enter_context(
                    zipfile.ZipFile(
                        reader_for_uri(
                            self.s3,
                            archive_uri,
                            version_id=defaults.FLIR_ARCHIVE_VERSION_ID,
                        )
                    )
                )
                sources.append((archive_uri, archive, enumerate_flir(archive)))
            kaist_archive = S3IndexedTar(
                self.s3,
                defaults.KAIST_ARCHIVE_URI,
                defaults.KAIST_INDEX_PATH,
                expected_size=defaults.KAIST_ARCHIVE_SIZE,
                expected_version_id=defaults.KAIST_ARCHIVE_VERSION_ID,
                expected_index_sha256=defaults.KAIST_INDEX_SHA256,
            )
            sources.append(
                (
                    defaults.KAIST_ARCHIVE_URI,
                    kaist_archive,
                    enumerate_kaist(kaist_archive),
                )
            )
            exclusions = load_static_exclusions()
            exclusion_source_keys = {
                (entry["dataset"], entry["source_id"])
                for entry in exclusions.values()
            }
            matched_exclusions: set[int] = set()
            pre_filter_index = 0
            for archive_uri, archive, candidates in sources:
                for candidate in candidates:
                    expected_exclusion = exclusions.get(pre_filter_index)
                    source_key = (candidate.dataset, candidate.source_id)
                    if expected_exclusion is not None:
                        if (
                            expected_exclusion["dataset"] != candidate.dataset
                            or expected_exclusion["source_id"] != candidate.source_id
                            or int(expected_exclusion["frame_count"])
                            != len(candidate.input_members)
                        ):
                            raise ValueError(
                                "Task 36 static exclusion does not match "
                                f"pre-filter candidate {pre_filter_index}"
                            )
                        matched_exclusions.add(pre_filter_index)
                        pre_filter_index += 1
                        continue
                    if source_key in exclusion_source_keys:
                        raise ValueError(
                            "Task 36 static exclusion source appeared at an unexpected index"
                        )
                    pre_filter_index += 1
                    if self.num_samples is not None and sample_index >= int(self.num_samples):
                        return outputs
                    candidate_index = sample_index
                    sample_index += 1
                    if self.selection is not None:
                        selected = self.selection.get(candidate_index)
                        if selected is None:
                            continue
                        if (selected.get("source_id") != candidate.source_id
                                or int(selected.get("frame_count", -1)) != len(candidate.input_members)):
                            raise ValueError(
                                f"Gate B selection does not match candidate {candidate_index}: "
                                f"{candidate.source_id}"
                            )
                        emitted_selection.add(candidate_index)
                    sample_id = f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{candidate_index:09d}"
                    destination = self.output_root / sample_id
                    if publish_uri and sample_exists(
                        sample_id,
                        publish_uri,
                        expected_commit=self.commit,
                        s3_client=self.s3,
                    ):
                        pass
                    elif destination.exists():
                        validate_task_sample(destination, expected_commit=self.commit)
                        if publish_uri:
                            publish_sample(
                                destination,
                                publish_uri,
                                expected_commit=self.commit,
                                s3_client=self.s3,
                            )
                    else:
                        with tempfile.TemporaryDirectory(prefix="task36-thermal-") as temporary:
                            temporary_path = Path(temporary)
                            input_path = temporary_path / "input.mp4"
                            target_path = temporary_path / "target.mp4"
                            input_media, target_media = render_candidate(
                                archive, candidate, input_path, target_path
                            )
                            if self.redacted_proxy:
                                proxy_input = temporary_path / "input-redacted-h264.mp4"
                                proxy_target = temporary_path / "target-h264.mp4"
                                make_validation_proxy(
                                    input_path,
                                    proxy_input,
                                    redact_rgb=True,
                                )
                                make_validation_proxy(
                                    target_path,
                                    proxy_target,
                                    redact_rgb=False,
                                )
                                input_path = proxy_input
                                target_path = proxy_target
                                input_media = video_metadata(input_path)
                                target_media = video_metadata(target_path)
                            digest = pair_digest(candidate)
                            optional = {
                                "pair_keys_sha256": digest,
                                "pair_count": len(candidate.input_members),
                                "first_input_member": candidate.input_members[0],
                                "last_input_member": candidate.input_members[-1],
                                "first_target_member": candidate.target_members[0],
                                "last_target_member": candidate.target_members[-1],
                            }
                            if candidate.dataset == defaults.KAIST_DATASET:
                                optional.update(
                                    {
                                        "native_fps": defaults.KAIST_FPS,
                                        "lighting": candidate.lighting,
                                        "temporal_sampling": "all consecutive paired frames",
                                        "source_archive_version_id": (
                                            defaults.KAIST_ARCHIVE_VERSION_ID
                                        ),
                                        "source_archive_sha256": (
                                            defaults.KAIST_ARCHIVE_SHA256
                                        ),
                                        "source_index_sha256": (
                                            defaults.KAIST_INDEX_SHA256
                                        ),
                                        "decoded_source_geometry": "640x512",
                                        "geometry_relationship": (
                                            "beam-splitter aligned visible/LWIR source pair; "
                                            "each 640x512 frame is independently letterboxed "
                                            "without cropping to 640x480"
                                        ),
                                    }
                                )
                            metadata = {
                                "schema_version": "1.2",
                                "sample_id": sample_id,
                                "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME,
                                         "modality": "v2v"},
                                "source": {"dataset": candidate.dataset, "split": candidate.split,
                                           "sample_id": candidate.source_id, "uri": archive_uri},
                                "media": {"input": {"file": "input_video.mp4", **input_media},
                                          "target": {"file": "target_video.mp4", **target_media}},
                                "pipeline": {"name": defaults.TASK_NAME,
                                             "version": defaults.PIPELINE_VERSION,
                                             "commit": self.commit},
                                "optional": optional,
                            }
                            metadata["identity"] = {
                                "sample_fingerprint": compute_sample_fingerprint(metadata)
                            }
                            write_sample(TaskSample(sample_id, defaults.PROMPT, input_path,
                                                    target_path, metadata), self.output_root)
                        validate_task_sample(destination, expected_commit=self.commit)
                        if publish_uri:
                            publish_sample(
                                destination,
                                publish_uri,
                                expected_commit=self.commit,
                                s3_client=self.s3,
                            )
                    outputs.append(str(destination))
            if pre_filter_index != 1668:
                raise ValueError(
                    f"Task 36 pre-filter candidate count differs: {pre_filter_index}"
                )
            if matched_exclusions != set(exclusions):
                raise ValueError(
                    "one or more Task 36 static exclusions were not matched"
                )
        if self.selection is not None:
            missing = set(self.selection) - emitted_selection
            if missing:
                raise ValueError(f"one or more Gate B selection candidates were not emitted: {sorted(missing)}")
        return outputs
