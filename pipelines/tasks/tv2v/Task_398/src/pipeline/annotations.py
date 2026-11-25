"""Parse the complete official LSVQ full-video annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, PipelineConfig


SOURCE_NAME = re.compile(
    r"^(?:backup2?|ia-batch(?:[1-9]|1[0-9]|2[0-4])|"
    r"yfcc-batch(?:[1-9]|1[0-9]|2[0-5]))/[A-Za-z0-9_.-]+$"
)
ANNOTATION_FILES = ("labels_train_test.csv", "labels_test_1080p.csv")
REQUIRED_COLUMNS = {"name", "height", "width", "mos", "frame_number"}


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_integer(value: str, field: str) -> int:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc
    if parsed != parsed.to_integral_value() or parsed <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return int(parsed)


@dataclass(frozen=True)
class Candidate:
    index: int
    annotation_file: str
    annotation_row: int
    source_name: str
    split: str
    mos_source_text: str
    mos: float
    displayed_mos: str
    declared_width: int
    declared_height: int
    declared_frame_count: int

    @property
    def archive_name(self) -> str:
        return f"{self.source_name.split('/', 1)[0]}.tar.gz"

    @property
    def member_name(self) -> str:
        return f"{self.source_name}.mp4"

    def sample_id(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        return f"{config.task_id}_{config.task_name}_{self.index:09d}"

    def record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "annotation_file": self.annotation_file,
            "annotation_row": self.annotation_row,
            "source_name": self.source_name,
            "split": self.split,
            "mos_source_text": self.mos_source_text,
            "mos": self.mos,
            "displayed_mos": self.displayed_mos,
            "declared_width": self.declared_width,
            "declared_height": self.declared_height,
            "declared_frame_count": self.declared_frame_count,
        }


def _parse_rows(path: Path, *, start_index: int) -> list[Candidate]:
    candidates: list[Candidate] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required columns")
        for row_number, row in enumerate(reader, start=2):
            name = (row.get("name") or "").strip()
            if not SOURCE_NAME.fullmatch(name):
                raise ValueError(f"invalid source name at {path.name}:{row_number}")
            mos_text = (row.get("mos") or "").strip()
            try:
                mos_decimal = Decimal(mos_text)
            except InvalidOperation as exc:
                raise ValueError(f"invalid MOS at {path.name}:{row_number}") from exc
            mos = float(mos_decimal)
            if not math.isfinite(mos) or not 0 <= mos <= 100:
                raise ValueError(f"MOS is outside 0–100 at {path.name}:{row_number}")
            displayed = str(
                mos_decimal.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            )
            if path.name == "labels_test_1080p.csv":
                split = "test-1080p"
            else:
                marker = (row.get("is_test") or "").strip().upper()
                if marker not in {"TRUE", "FALSE"}:
                    raise ValueError(f"invalid is_test at {path.name}:{row_number}")
                split = "test" if marker == "TRUE" else "train"
            candidates.append(
                Candidate(
                    index=start_index + len(candidates),
                    annotation_file=path.name,
                    annotation_row=row_number,
                    source_name=name,
                    split=split,
                    mos_source_text=mos_text,
                    mos=mos,
                    displayed_mos=displayed,
                    declared_width=_positive_integer(row["width"], "width"),
                    declared_height=_positive_integer(row["height"], "height"),
                    declared_frame_count=_positive_integer(
                        row["frame_number"], "frame_number"
                    ),
                )
            )
    return candidates


def build_candidates(
    labels_root: str | Path,
    *,
    strict_counts: bool = True,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[list[Candidate], dict[str, Any]]:
    config.validate()
    root = Path(labels_root)
    annotated_candidates: list[Candidate] = []
    file_rows: dict[str, int] = {}
    file_sha256: dict[str, str] = {}
    for name in ANNOTATION_FILES:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        parsed = _parse_rows(path, start_index=len(annotated_candidates))
        annotated_candidates.extend(parsed)
        file_rows[name] = len(parsed)
        file_sha256[name] = sha256_file(path)
    if strict_counts and file_rows != {
        "labels_train_test.csv": config.expected_train_test_rows,
        "labels_test_1080p.csv": config.expected_1080p_rows,
    }:
        raise ValueError("official LSVQ annotation row counts drifted")
    names = [candidate.source_name for candidate in annotated_candidates]
    if len(names) != len(set(names)):
        raise ValueError("official LSVQ annotations contain duplicate source names")
    candidates: list[Candidate] = []
    excluded_candidates: list[dict[str, Any]] = []
    for candidate in annotated_candidates:
        panel_width, panel_height = config.score_panel_dimensions(
            candidate.declared_width, candidate.declared_height
        )
        if config.supports_legible_score_panel(
            candidate.declared_width, candidate.declared_height
        ):
            candidates.append(candidate)
            continue
        excluded_candidates.append(
            {
                **candidate.record(),
                "panel_width": panel_width,
                "panel_height": panel_height,
                "exclusion_reason": "score-panel-below-144x45-legibility-floor",
            }
        )
    records = [candidate.record() for candidate in candidates]
    eligibility_policy = {
        "name": "minimum-proportional-score-panel",
        "minimum_width": config.min_panel_width,
        "minimum_height": config.min_panel_height,
        "reason": "keep the numeric score machine- and human-readable",
    }
    digest = canonical_sha256(
        {
            "eligibility_policy": eligibility_policy,
            "candidates": records,
            "excluded_candidates": excluded_candidates,
        }
    )
    return candidates, {
        "schema_version": "task-398-candidate-inventory/3",
        "task": {"id": config.task_id, "name": config.task_name},
        "annotation_row_count": len(annotated_candidates),
        "candidate_count": len(candidates),
        "excluded_candidate_count": len(excluded_candidates),
        "file_rows": file_rows,
        "file_sha256": file_sha256,
        "eligibility_policy": eligibility_policy,
        "candidate_inventory_sha256": digest,
        "candidates": records,
        "excluded_candidates": excluded_candidates,
    }


def candidates_by_index(candidates: list[Candidate]) -> dict[int, Candidate]:
    indexed = {candidate.index: candidate for candidate in candidates}
    if len(indexed) != len(candidates):
        raise ValueError("candidate inventory contains duplicate indices")
    return indexed
