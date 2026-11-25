"""Task_144 deterministic candidate selection and sample generation."""

from __future__ import annotations

import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
from core.base import TaskSample, canonical_fingerprint, write_sample

from .config import PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_URI, TASK_ID, TASK_NAME
from .render import encode, numeric_stem, render_masks


class Task144Pipeline:
    def __init__(self, archive: Path, output: Path, pipeline_commit: str):
        self.archive = archive
        self.output = output
        self.pipeline_commit = pipeline_commit

    @staticmethod
    def download_raw(destination: Path) -> Path:
        parsed = urlparse(RAW_URI)
        destination.parent.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(
            parsed.netloc, parsed.path.lstrip("/"), str(destination)
        )
        return destination

    def candidates(self) -> list[tuple[str, str]]:
        with tarfile.open(self.archive, "r:") as archive:
            train = archive.extractfile("VIPSeg/train.txt").read().decode().split()
            validation = archive.extractfile("VIPSeg/val.txt").read().decode().split()
        return [("train", video_id) for video_id in sorted(train)] + [
            ("validation", video_id) for video_id in sorted(validation)
        ]

    def _extract_many(self, video_ids: set[str], root: Path) -> None:
        wanted = {
            f"VIPSeg/{kind}/{video_id}/"
            for video_id in video_ids
            for kind in ("imgs", "panomasks")
        }
        with tarfile.open(self.archive, "r:") as archive:
            for member in archive:
                if not member.isfile() or not any(
                    member.name.startswith(prefix) for prefix in wanted
                ):
                    continue
                relative = Path(member.name).relative_to("VIPSeg")
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with (
                    archive.extractfile(member) as source,
                    destination.open("wb") as target,
                ):
                    shutil.copyfileobj(source, target)

    @staticmethod
    def _pair(split: str, video_id: str, root: Path) -> tuple[list[Path], list[Path]]:
        rgb = sorted((root / "imgs" / video_id).glob("*.jpg"), key=numeric_stem)
        masks = sorted((root / "panomasks" / video_id).glob("*.png"), key=numeric_stem)
        if not rgb or len(rgb) != len(masks):
            raise ValueError(f"incomplete RGB/mask pair: {split}/{video_id}")
        if [path.stem for path in rgb] != [path.stem for path in masks]:
            raise ValueError(f"frame identity mismatch: {split}/{video_id}")
        return rgb, masks

    def generate_one(
        self,
        index: int,
        split: str,
        video_id: str,
        source_root: Path,
    ) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            rgb, masks = self._pair(split, video_id, source_root)
            normalized_rgb = temporary / "rgb"
            normalized_rgb.mkdir()
            for frame_index, source in enumerate(rgb):
                (normalized_rgb / f"{frame_index:06d}.jpg").symlink_to(source)
            input_path = temporary / "input_video.mp4"
            target_path = temporary / "target_video.mp4"
            input_media = encode(sorted(normalized_rgb.glob("*.jpg")), input_path)
            colors = render_masks(masks, temporary / "masks")
            target_media = encode(
                sorted((temporary / "masks").glob("*.png")), target_path
            )
            if input_media != target_media:
                raise ValueError(f"input/target alignment mismatch: {video_id}")
            optional = {
                "source_frame_count": len(rgb),
                "instance_count": len(colors),
                "instance_color_rgb": {
                    str(key): list(value) for key, value in colors.items()
                },
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "VIPSeg",
                    "split": split,
                    "sample_id": video_id,
                    "uri": f"{RAW_URI}#VIPSeg/imgs/{video_id}",
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.pipeline_commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(sample_id, input_path, target_path, PROMPT, metadata),
                self.output,
            )
            if skipped:
                raise RuntimeError(
                    f"unexpected existing sample during generation: {sample_id}"
                )
            return destination

    def run(
        self,
        num_samples: int | None = None,
        source_ids: list[str] | None = None,
    ) -> dict[str, int]:
        indexed_candidates = list(enumerate(self.candidates()))
        if num_samples is not None and source_ids:
            raise ValueError("--num-samples and --source-ids are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            indexed_candidates = indexed_candidates[:num_samples]
        elif source_ids:
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("--source-ids must not contain duplicates")
            wanted = set(source_ids)
            indexed_candidates = [
                (index, candidate)
                for index, candidate in indexed_candidates
                if candidate[1] in wanted
            ]
            found = {candidate[1] for _, candidate in indexed_candidates}
            missing = sorted(wanted - found)
            if missing:
                raise ValueError(f"unknown source IDs: {missing}")
        counts = {"processed": 0, "skipped": 0, "failed": 0}
        pending = []
        from core.base import validate_sample

        for index, candidate in indexed_candidates:
            sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
            destination = self.output / sample_id
            if destination.exists():
                validate_sample(destination)
                metadata = json.loads((destination / "metadata.json").read_text())
                expected_source = {
                    "dataset": "VIPSeg",
                    "split": candidate[0],
                    "sample_id": candidate[1],
                    "uri": f"{RAW_URI}#VIPSeg/imgs/{candidate[1]}",
                }
                if metadata["source"] != expected_source:
                    raise RuntimeError(f"existing sample source collision: {sample_id}")
                if metadata["pipeline"]["commit"] != self.pipeline_commit:
                    raise RuntimeError(
                        f"existing sample producing-commit collision: {sample_id}"
                    )
                if (destination / "prompt.txt").read_text() != PROMPT + "\n":
                    raise RuntimeError(f"existing sample prompt collision: {sample_id}")
                counts["skipped"] += 1
            else:
                pending.append((index, candidate))
        if not pending:
            return counts
        with tempfile.TemporaryDirectory(prefix="task144-source-") as source_name:
            source_root = Path(source_name)
            self._extract_many({candidate[1] for _, candidate in pending}, source_root)
            for index, (split, video_id) in pending:
                try:
                    self.generate_one(index, split, video_id, source_root)
                    counts["processed"] += 1
                except Exception:
                    counts["failed"] += 1
                    raise
        return counts
