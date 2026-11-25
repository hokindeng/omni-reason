"""Deterministic local-staging pipeline for Ditto-1M local editing pairs."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET,
    EXPECTED_ROWS,
    EXPECTED_UNIQUE_SOURCES,
    EXPECTED_UNIQUE_TARGETS,
    METADATA_RELATIVE_PATH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_METADATA_URI,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    row_index: int
    instruction: str
    source_path: str
    edited_path: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_sample_id(self) -> str:
        return f"{self.source_path}=>{self.edited_path}"

    @property
    def instruction_sha256(self) -> str:
        return hashlib.sha256(self.instruction.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probe(path: Path) -> dict[str, Any]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    if min(width, height, frames, decoded) <= 0 or fps <= 0:
        raise ValueError(f"invalid media probe: {path}")
    if decoded != frames:
        raise ValueError(f"frame-count mismatch while decoding {path}: {frames} vs {decoded}")
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frames,
    }


class DittoLocalPipeline:
    def __init__(
        self,
        *,
        metadata_path: Path,
        source_root: Path,
        output_root: Path,
        expected_commit: str,
        source_metadata_sha256: str | None = None,
    ) -> None:
        self.metadata_path = metadata_path
        self.source_root = source_root
        self.output_root = output_root
        self.expected_commit = expected_commit
        self.metadata_sha256 = source_metadata_sha256 or _sha256_file(metadata_path)
        self.candidates = self._load_candidates()

    def _load_candidates(self) -> tuple[Candidate, ...]:
        rows = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) != EXPECTED_ROWS:
            raise ValueError(f"expected {EXPECTED_ROWS} metadata rows")
        candidates: list[Candidate] = []
        triples: set[tuple[str, str, str]] = set()
        sources: set[str] = set()
        targets: set[str] = set()
        for row_index, row in enumerate(rows):
            if set(row) != {"instruction", "source_path", "edited_path"}:
                raise ValueError(f"unexpected metadata keys at row {row_index}")
            instruction = row["instruction"].strip()
            source_path = row["source_path"]
            edited_path = row["edited_path"]
            if not instruction or not source_path.startswith("local/") or not edited_path.startswith("local/"):
                raise ValueError(f"invalid local metadata row {row_index}")
            triple = (source_path, edited_path, instruction)
            if triple in triples:
                raise ValueError(f"duplicate metadata triple at row {row_index}")
            triples.add(triple)
            sources.add(source_path)
            targets.add(edited_path)
            candidates.append(Candidate(len(candidates) + 1, row_index, instruction, source_path, edited_path))
        if len(sources) != EXPECTED_UNIQUE_SOURCES or len(targets) != EXPECTED_UNIQUE_TARGETS:
            raise ValueError("Ditto local metadata census differs from the frozen source facts")
        return tuple(candidates)

    def select(self, *, num_samples: int | None = None, sample_indices: tuple[int, ...] | None = None) -> tuple[Candidate, ...]:
        if num_samples is not None and sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if sample_indices is not None:
            if not sample_indices or min(sample_indices) < 1 or max(sample_indices) > len(self.candidates):
                raise ValueError("sample_indices must be 1-based candidate ordinals")
            if len(set(sample_indices)) != len(sample_indices):
                raise ValueError("sample_indices must be unique")
            return tuple(self.candidates[index - 1] for index in sorted(sample_indices))
        return self.candidates[:num_samples] if num_samples is not None else self.candidates

    def _path(self, relative: str) -> Path:
        path = (self.source_root / relative).resolve()
        root = self.source_root.resolve()
        if root not in path.parents:
            raise ValueError(f"source path escapes staging root: {relative}")
        return path

    def _metadata(self, candidate: Candidate, input_facts: dict[str, Any], target_facts: dict[str, Any]) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET,
                "split": "publisher-unsplit",
                "sample_id": candidate.source_sample_id,
                "uri": f"{RAW_METADATA_URI}#row={candidate.row_index}",
            },
            "media": {"input": input_facts, "target": target_facts},
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": self.expected_commit},
            "optional": {
                "source_revision": SOURCE_REVISION,
                "metadata_sha256": self.metadata_sha256,
                "metadata_row_index": candidate.row_index,
                "source_path": candidate.source_path,
                "edited_path": candidate.edited_path,
                "instruction_sha256": candidate.instruction_sha256,
            },
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=self.expected_commit, require_1_2=True)
        return metadata

    def _validate_existing(self, candidate: Candidate, destination: Path) -> dict[str, Any]:
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=self.expected_commit, require_1_2=True)
        if metadata["source"]["sample_id"] != candidate.source_sample_id or metadata["optional"]["metadata_row_index"] != candidate.row_index:
            raise ValueError(f"existing sample identity differs: {destination}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != candidate.instruction:
            raise ValueError(f"existing prompt differs: {destination}")
        return {"sample_id": candidate.sample_id, "action": "skipped-valid"}

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.output_root / candidate.sample_id
        if destination.exists():
            return self._validate_existing(candidate, destination)
        source = self._path(candidate.source_path)
        edited = self._path(candidate.edited_path)
        if not source.is_file() or not edited.is_file():
            raise FileNotFoundError(f"staged Raw pair is absent: {candidate.source_path}, {candidate.edited_path}")
        destination.mkdir(parents=True)
        try:
            shutil.copyfile(source, destination / "input_video.mp4")
            shutil.copyfile(edited, destination / "target_video.mp4")
            (destination / "prompt.txt").write_text(candidate.instruction, encoding="utf-8")
            input_facts = _probe(destination / "input_video.mp4")
            target_facts = _probe(destination / "target_video.mp4")
            metadata = self._metadata(candidate, input_facts, target_facts)
            (destination / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"sample_id": candidate.sample_id, "action": "created", "input_sha256": _sha256_file(destination / "input_video.mp4"), "target_sha256": _sha256_file(destination / "target_video.mp4")}
        except Exception:
            shutil.rmtree(destination)
            raise

    def generate(self, selected: tuple[Candidate, ...]) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results = [self.generate_one(candidate) for candidate in selected]
        return {
            "schema": "tv2v-generation-audit/1",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "metadata_sha256": self.metadata_sha256,
            "candidate_count": len(self.candidates),
            "selected_count": len(selected),
            "results": results,
        }
