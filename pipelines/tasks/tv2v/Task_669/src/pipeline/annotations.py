"""Parse the fixed DarkAct multimodal train definition without mixing split variants."""
from __future__ import annotations
import hashlib, json
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from .config import DEFAULT_CONFIG, PUBLISHER_LABELS, PipelineConfig

ANNOTATION_RELATIVE_PATH = "ARIM_v1/annotations/_multimodal_train_annotations.txt"

def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size): digest.update(chunk)
    return digest.hexdigest()

def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class Candidate:
    index: int
    rgb_path: str
    thermal_path: str
    class_id: int
    publisher_label: str
    folder_label: str
    filename_prefix: str
    @property
    def source_relative_path(self) -> str: return f"ARIM_v1/videos/{self.thermal_path}"
    def sample_id(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        return f"{config.sample_prefix}_{self.index:09d}"
    def manifest_dict(self) -> dict[str, Any]:
        value = asdict(self); value["source_relative_path"] = self.source_relative_path; return value

def _stem_identity(path: str, suffix: str) -> str:
    stem = PurePosixPath(path).stem
    if not stem.endswith(suffix): raise ValueError(f"source filename lacks {suffix}: {path}")
    return stem[:-len(suffix)]

def build_candidate_inventory(annotation_path: str | Path, *,
        config: PipelineConfig = DEFAULT_CONFIG, enforce_counts: bool = True) -> dict[str, Any]:
    config.validate(); path = Path(annotation_path); rows = path.read_text(encoding="utf-8").splitlines()
    if enforce_counts and len(rows) != config.expected_train_candidates:
        raise ValueError(f"expected 8769 train rows, got {len(rows)}")
    candidates, seen = [], set(); counts = {label: 0 for label in PUBLISHER_LABELS}
    for index, line in enumerate(rows):
        fields = line.split()
        if len(fields) != 3: raise ValueError(f"annotation row {index} must contain three fields")
        rgb, thermal, raw_class = fields
        try: class_id = int(raw_class)
        except ValueError as exc: raise ValueError(f"annotation row {index} class ID is invalid") from exc
        if class_id not in range(config.expected_classes): raise ValueError("class ID is outside 0..26")
        if not rgb.startswith("RGB/") or not thermal.startswith("Thermal/"): raise ValueError("modality path is invalid")
        rp, tp = PurePosixPath(rgb).parts, PurePosixPath(thermal).parts
        if len(rp) != 3 or len(tp) != 3 or rp[1] != tp[1]: raise ValueError("pair folders differ")
        if _stem_identity(rgb, "_rgb") != _stem_identity(thermal, "_inf"): raise ValueError("pair identities differ")
        if (rgb, thermal) in seen: raise ValueError("duplicate pair")
        seen.add((rgb, thermal)); identity = _stem_identity(thermal, "_inf"); marker = identity.find("_25")
        candidate = Candidate(index, rgb, thermal, class_id, PUBLISHER_LABELS[class_id], tp[1],
                              identity if marker < 0 else identity[:marker])
        counts[candidate.publisher_label] += 1; candidates.append(candidate.manifest_dict())
    inventory = {"schema_version": "task-669-candidate-inventory/1",
        "task": {"id": config.task_id, "name": config.task_name}, "source_dataset": config.source_dataset,
        "source_revision": config.source_revision, "annotation_relative_path": ANNOTATION_RELATIVE_PATH,
        "annotation_sha256": sha256_file(path), "candidate_count": len(candidates),
        "class_counts": counts, "candidates": candidates}
    inventory["inventory_sha256"] = canonical_sha256(inventory); return inventory

def candidates_from_inventory(value: dict[str, Any]) -> tuple[Candidate, ...]:
    if value.get("schema_version") != "task-669-candidate-inventory/1": raise ValueError("invalid inventory schema")
    rows = value.get("candidates")
    if not isinstance(rows, list): raise ValueError("candidate inventory has no list")
    output = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("index") != index: raise ValueError("candidate order is invalid")
        output.append(Candidate(index, str(row["rgb_path"]), str(row["thermal_path"]), int(row["class_id"]),
            str(row["publisher_label"]), str(row["folder_label"]), str(row["filename_prefix"])))
    return tuple(output)
