"""Deterministic DAVIS-to-V2V pipeline for Task 15."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import boto3
import imageio.v2 as imageio
import numpy as np
from botocore.exceptions import ClientError
from core import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from PIL import Image

from . import config as defaults

CANONICAL_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)

CURATED_DESCRIPTIONS = {
    "blackswan": (
        "a calm pond edged by pale concrete and dense green shrubs, with soft "
        "foliage reflections on the water"
    ),
    "dog-agility": (
        "an outdoor dog-agility course on grass, with red-and-white weave poles, "
        "green fencing, trees, and a small building behind"
    ),
    "dance-twirl": (
        "a sunny street performance beside landscaped grasses and seated "
        "spectators, with pale buildings in the background"
    ),
    "car-shadow": (
        "a bright urban intersection with dark asphalt, white crosswalk markings, "
        "traffic lights, pale civic buildings, and sidewalks"
    ),
    "gold-fish": "a blue-lit aquarium with dark rocks, green aquatic plants, and clear water",
    "schoolgirls": (
        "a rural roadside beside a concrete wall and leafy trees, with a small "
        "shrine and nearby homes"
    ),
    "soapbox": (
        "a sloped residential street with a wooden launch ramp, spectators behind "
        "metal barriers, houses, hedges, and bright daylight"
    ),
    "lab-coat": (
        "a sunny sports field bordered by a dark fence, bare trees, and distant buildings"
    ),
}


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    sequence: str
    rgb_members: tuple[str, ...]
    mask_members: tuple[str, ...]
    width: int
    height: int

    @property
    def sample_id(self) -> str:
        return f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{self.ordinal:09d}"

    @property
    def packaging_exclusion(self) -> str | None:
        if self.width % 2 or self.height % 2:
            return (
                f"native geometry {self.width}x{self.height} is incompatible "
                "with H.264/yuv420p"
            )
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _description(sequence: str) -> tuple[str, str]:
    if sequence in CURATED_DESCRIPTIONS:
        return CURATED_DESCRIPTIONS[sequence], "curated-v1"
    return (
        "a temporally coherent natural real-world background consistent with the recorded foreground motion and scene",
        "task-default-v1",
    )


def _read_split(archive: zipfile.ZipFile, split: str) -> list[str]:
    member = f"DAVIS/ImageSets/2017/{split}.txt"
    try:
        values = archive.read(member).decode("utf-8").splitlines()
    except KeyError as exc:
        raise ValueError(f"Raw archive is missing {member}") from exc
    sequences = sorted({value.strip() for value in values if value.strip()})
    if not sequences:
        raise ValueError(f"Raw archive has an empty {split} split")
    return sequences


def discover_candidates(archive: zipfile.ZipFile) -> list[Candidate]:
    names = set(archive.namelist())
    candidates: list[Candidate] = []
    ordinal = 0
    for split in ("train", "val"):
        for sequence in _read_split(archive, split):
            rgb_prefix = f"DAVIS/JPEGImages/480p/{sequence}/"
            mask_prefix = f"DAVIS/Annotations/480p/{sequence}/"
            rgbs = sorted(
                name for name in names if name.startswith(rgb_prefix) and name.endswith(".jpg")
            )
            masks = sorted(
                name for name in names if name.startswith(mask_prefix) and name.endswith(".png")
            )
            rgb_stems = [Path(name).stem for name in rgbs]
            mask_stems = [Path(name).stem for name in masks]
            if not rgbs or rgb_stems != mask_stems:
                raise ValueError(f"{split}/{sequence}: RGB/mask pairing is incomplete")
            first_rgb = _decode_rgb(archive, rgbs[0])
            first_mask = _decode_mask(archive, masks[0])
            if first_rgb.shape[:2] != first_mask.shape:
                raise ValueError(f"{split}/{sequence}: first RGB/mask geometry mismatch")
            height, width = first_rgb.shape[:2]
            candidates.append(
                Candidate(
                    ordinal,
                    split,
                    sequence,
                    tuple(rgbs),
                    tuple(masks),
                    width,
                    height,
                )
            )
            ordinal += 1
    if len(candidates) != 90:
        raise ValueError(f"Expected 90 DAVIS candidates, found {len(candidates)}")
    return candidates


def _decode_rgb(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(member))) as image:
        return np.asarray(image.convert("RGB"))


def _decode_mask(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(member))) as image:
        values = np.asarray(image)
    if values.ndim == 3:
        values = np.any(values != 0, axis=2)
    return values != 0


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    writer = imageio.get_writer(
        path,
        fps=defaults.FPS,
        codec="libx264",
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
        macro_block_size=1,
        pixelformat="yuv420p",
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def _video_metadata(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"{path}: expected one video stream")
    stream = streams[0]
    numerator, denominator = stream["avg_frame_rate"].split("/")
    fps = float(numerator) / float(denominator)
    if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
        raise ValueError(f"{path}: expected H.264/yuv420p")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": int(stream["nb_read_frames"]),
    }


def validate_sample(sample_dir: Path, expected_commit: str) -> dict:
    names = sorted(path.name for path in sample_dir.iterdir() if path.is_file())
    if names != sorted(CANONICAL_FILES):
        raise ValueError(f"{sample_dir}: sample must contain exactly the canonical four files")
    if any((sample_dir / name).stat().st_size == 0 for name in CANONICAL_FILES):
        raise ValueError(f"{sample_dir}: sample contains an empty file")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if prompt != metadata["optional"]["prompt"]["text"]:
        raise ValueError(f"{sample_dir}: Prompt bytes disagree with metadata")
    input_media = _video_metadata(sample_dir / "input_video.mp4")
    target_media = _video_metadata(sample_dir / "target_video.mp4")
    if input_media != metadata["media"]["input"] or target_media != metadata["media"]["target"]:
        raise ValueError(f"{sample_dir}: decoded media disagrees with metadata")
    if input_media != {**target_media, "file": "input_video.mp4"}:
        raise ValueError(f"{sample_dir}: Input and Target timing/geometry must align")
    return metadata


class TaskPipeline:
    def __init__(self, values: dict | None = None, *, s3_client=None):
        values = values or {}
        self.repository_root = Path(__file__).resolve().parents[5]
        self.raw_archive = Path(values.get("raw_archive", defaults.RAW_ARCHIVE))
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.num_samples = values.get("num_samples")
        self.sample_indices = tuple(sorted(set(values.get("sample_indices", ()))))
        self.publish_s3_uri = values.get("publish_s3_uri")
        self.expected_commit = values.get("expected_commit")
        self.s3 = s3_client or boto3.client("s3", region_name="us-east-2")

    def _commit(self) -> str:
        commit = resolve_clean_commit(self.repository_root)
        if self.expected_commit and self.expected_commit != commit:
            raise ValueError("--expected-commit does not match clean repository HEAD")
        return commit

    def _ensure_raw(self) -> None:
        if self.raw_archive.exists():
            return
        self.raw_archive.parent.mkdir(parents=True, exist_ok=True)
        parsed = urlparse(defaults.RAW_S3_URI)
        temporary = self.raw_archive.with_suffix(".partial")
        if temporary.exists():
            raise ValueError(f"Refusing to overwrite partial Raw download {temporary}")
        self.s3.download_file(parsed.netloc, parsed.path.lstrip("/"), str(temporary))
        temporary.replace(self.raw_archive)

    def _selected(self, candidates: list[Candidate]) -> list[Candidate]:
        if self.sample_indices:
            requested = set(self.sample_indices)
            selected = [item for item in candidates if item.ordinal in requested]
            found = {item.ordinal for item in selected}
            if found != requested:
                raise ValueError(f"Unknown candidate indices: {sorted(requested - found)}")
            excluded = {
                item.ordinal: item.packaging_exclusion
                for item in selected
                if item.packaging_exclusion
            }
            if excluded:
                raise ValueError(f"Requested candidates are packaging-ineligible: {excluded}")
            return selected
        eligible = [item for item in candidates if not item.packaging_exclusion]
        if self.num_samples is None:
            return eligible
        return eligible[: self.num_samples]

    def _render(
        self, archive: zipfile.ZipFile, candidate: Candidate, commit: str
    ) -> Path:
        destination = self.output_root / candidate.sample_id
        if destination.exists():
            validate_sample(destination, commit)
            return destination
        self.output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{candidate.sample_id}.", dir=self.output_root) as temp:
            sample_dir = Path(temp) / candidate.sample_id
            sample_dir.mkdir()
            inputs: list[np.ndarray] = []
            targets: list[np.ndarray] = []
            foreground_pixels = 0
            background_pixels = 0
            for rgb_member, mask_member in zip(candidate.rgb_members, candidate.mask_members):
                rgb = _decode_rgb(archive, rgb_member)
                mask = _decode_mask(archive, mask_member)
                if rgb.shape[:2] != mask.shape:
                    raise ValueError(f"{candidate.sequence}: RGB/mask geometry mismatch")
                if rgb.shape[:2] != (candidate.height, candidate.width):
                    raise ValueError(
                        f"{candidate.sequence}: frame geometry changed within the sequence"
                    )
                input_frame = np.empty_like(rgb)
                input_frame[:] = defaults.GREEN_RGB
                input_frame[mask] = rgb[mask]
                if not np.array_equal(input_frame[mask], rgb[mask]):
                    raise AssertionError("foreground construction mismatch")
                if not np.all(input_frame[~mask] == defaults.GREEN_RGB):
                    raise AssertionError("background construction mismatch")
                foreground_pixels += int(mask.sum())
                background_pixels += int((~mask).sum())
                inputs.append(input_frame)
                targets.append(rgb)
            if foreground_pixels == 0:
                raise ValueError(f"{candidate.sequence}: entire sequence has no foreground")

            _write_video(sample_dir / "input_video.mp4", inputs)
            _write_video(sample_dir / "target_video.mp4", targets)
            description, description_source = _description(candidate.sequence)
            prompt = defaults.PROMPT_TEMPLATE.format(description=description)
            (sample_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            input_media = _video_metadata(sample_dir / "input_video.mp4")
            target_media = _video_metadata(sample_dir / "target_video.mp4")
            optional = {
                "source_sequence": {
                    "release": "DAVIS-2017-trainval-480p",
                    "sequence": candidate.sequence,
                    "frame_start": Path(candidate.rgb_members[0]).stem,
                    "frame_end": Path(candidate.rgb_members[-1]).stem,
                    "mask_union_rule": "palette-index>0",
                },
                "construction": {
                    "green_rgb": list(defaults.GREEN_RGB),
                    "foreground_pixels": foreground_pixels,
                    "background_pixels": background_pixels,
                    "preencode_foreground_mismatches": 0,
                    "preencode_background_mismatches": 0,
                },
                "prompt": {
                    "description_source": description_source,
                    "text": prompt,
                },
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": candidate.sample_id,
                "task": {
                    "id": defaults.TASK_ID,
                    "name": defaults.TASK_NAME,
                    "modality": "v2v",
                },
                "source": {
                    "dataset": "DAVIS-2017-trainval-480p",
                    "split": candidate.split,
                    "sample_id": candidate.sequence,
                    "uri": defaults.RAW_S3_URI,
                },
                "media": {"input": input_media, "target": target_media},
                "pipeline": {
                    "name": defaults.TASK_NAME,
                    "version": defaults.PIPELINE_VERSION,
                    "commit": commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            (sample_dir / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            validate_sample(sample_dir, commit)
            shutil.move(str(sample_dir), destination)
        return destination

    def _publish(self, sample_dir: Path) -> None:
        if not self.publish_s3_uri:
            return
        parsed = urlparse(self.publish_s3_uri.rstrip("/"))
        if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__":
            raise ValueError("Publication requires an s3://__OMNI_TV2V_BUCKET__ URI")
        key_root = parsed.path.strip("/")
        allowed = (
            r"validation/Task_15_background_replacement/runs/[0-9a-f]{64}/gate-b",
            r"final/taxonomy/Task_15_background_replacement/runs/[0-9a-f]{64}",
        )
        if not any(re.fullmatch(pattern, key_root) for pattern in allowed):
            raise ValueError("Publication is outside the Task 15 versioned namespace")
        for filename in CANONICAL_FILES:
            key = f"{key_root}/{sample_dir.name}/{filename}"
            try:
                self.s3.head_object(Bucket=parsed.netloc, Key=key)
            except ClientError as error:
                if error.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"}:
                    raise
            else:
                raise ValueError(f"Refusing to overwrite s3://{parsed.netloc}/{key}")
        for filename in CANONICAL_FILES:
            key = f"{key_root}/{sample_dir.name}/{filename}"
            self.s3.upload_file(str(sample_dir / filename), parsed.netloc, key)

    def run(self) -> list[Path]:
        commit = self._commit()
        self._ensure_raw()
        with zipfile.ZipFile(self.raw_archive) as archive:
            if archive.testzip() is not None:
                raise ValueError("Raw archive CRC verification failed")
            candidates = discover_candidates(archive)
            selected = self._selected(candidates)
            outputs = []
            for candidate in selected:
                output = self._render(archive, candidate, commit)
                self._publish(output)
                outputs.append(output)
        return outputs
