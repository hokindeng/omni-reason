"""Official Something-Something V2 parsing and deterministic Task 365 census."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, EXCLUDED_SOURCE_CANDIDATES, PipelineConfig

SPLIT_ORDER = {"train": 0, "validation": 1}
ANNOTATION_FILES = {"train": "train.json", "validation": "validation.json"}
INDEX_POLICY = (
    "filter exact frozen exclusions, then assign zero-based contiguous "
    "accepted-candidate indexes in source split/numeric-video order"
)


@dataclass(frozen=True)
class Candidate:
    index: int
    source_index: int
    split: str
    video_id: str
    label: str
    template: str
    placeholders: tuple[str, ...]
    class_id: int

    @property
    def source_relative_path(self) -> str:
        return f"videos/{self.video_id}.webm"

    def sample_id(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        return f"{config.sample_prefix}_{self.index:09d}"

    def manifest_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["placeholders"] = list(self.placeholders)
        value["source_relative_path"] = self.source_relative_path
        return value


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON {path}") from exc


def _normalized_template_key(template: str) -> str:
    return " ".join(template.replace("[", "").replace("]", "").split())


def load_label_classes(
    labels_root: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_counts: bool = True,
) -> tuple[dict[str, int], str]:
    config.validate()
    path = Path(labels_root) / "labels.json"
    payload = _load_json(path)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("labels.json must be a non-empty object")
    classes: dict[str, int] = {}
    for raw_template, raw_class in payload.items():
        if not isinstance(raw_template, str) or not raw_template.strip():
            raise ValueError("labels.json contains an invalid template")
        try:
            class_id = int(raw_class)
        except (TypeError, ValueError) as exc:
            raise ValueError("labels.json contains an invalid class ID") from exc
        key = " ".join(raw_template.split())
        if key in classes or class_id < 0:
            raise ValueError("labels.json contains duplicate/negative classes")
        classes[key] = class_id
    if len(set(classes.values())) != len(classes):
        raise ValueError("labels.json class IDs are not unique")
    if enforce_counts and len(classes) != config.expected_templates:
        raise ValueError(
            f"labels.json expected {config.expected_templates} templates, got {len(classes)}"
        )
    return classes, sha256_file(path)


def _read_split(
    path: Path,
    split: str,
    classes: dict[str, int],
    *,
    expected_count: int,
    enforce_counts: bool,
) -> tuple[list[dict[str, Any]], str]:
    payload = _load_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"{path.name} must contain a list")
    if enforce_counts and len(payload) != expected_count:
        raise ValueError(
            f"{path.name} expected {expected_count} records, got {len(payload)}"
        )
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row_index, item in enumerate(payload):
        context = f"{path.name}[{row_index}]"
        if not isinstance(item, dict) or set(item) != {
            "id",
            "label",
            "template",
            "placeholders",
        }:
            raise ValueError(f"{context}: annotation fields are not canonical")
        video_id = str(item["id"])
        label = item["label"]
        template = item["template"]
        placeholders = item["placeholders"]
        if (
            not video_id.isdigit()
            or int(video_id) <= 0
            or video_id in seen
            or not isinstance(label, str)
            or not label.strip()
            or not isinstance(template, str)
            or not template.strip()
            or not isinstance(placeholders, list)
            or not placeholders
            or not all(isinstance(value, str) and value.strip() for value in placeholders)
        ):
            raise ValueError(f"{context}: invalid ID, text, or placeholders")
        seen.add(video_id)
        template = " ".join(template.split())
        class_key = _normalized_template_key(template)
        if class_key not in classes:
            raise ValueError(f"{context}: unknown template {template!r}")
        records.append(
            {
                "split": split,
                "video_id": video_id,
                "label": " ".join(label.split()),
                "template": template,
                "placeholders": tuple(" ".join(value.split()) for value in placeholders),
                "class_id": classes[class_key],
            }
        )
    records.sort(key=lambda item: int(item["video_id"]))
    return records, sha256_file(path)


def build_candidate_inventory(
    labels_root: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_counts: bool = True,
) -> dict[str, Any]:
    config.validate()
    root = Path(labels_root)
    classes, labels_sha = load_label_classes(
        root, config=config, enforce_counts=enforce_counts
    )
    records: list[dict[str, Any]] = []
    annotation_sha256 = {"labels.json": labels_sha}
    expected = {
        "train": config.expected_train_source_records,
        "validation": config.expected_validation_source_records,
    }
    source_split_counts: dict[str, int] = {}
    for split in ("train", "validation"):
        rows, digest = _read_split(
            root / ANNOTATION_FILES[split],
            split,
            classes,
            expected_count=expected[split],
            enforce_counts=enforce_counts,
        )
        source_split_counts[split] = len(rows)
        annotation_sha256[ANNOTATION_FILES[split]] = digest
        records.extend(rows)
    all_ids = [row["video_id"] for row in records]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("train/validation contain duplicate video IDs")
    if enforce_counts and len(records) != config.expected_source_candidates:
        raise ValueError("source candidate population differs from frozen count")

    exclusion_by_source_index = {
        item.source_index: item for item in EXCLUDED_SOURCE_CANDIDATES
    }
    if len(exclusion_by_source_index) != len(EXCLUDED_SOURCE_CANDIDATES):
        raise ValueError("Task 365 exclusion source indexes are not unique")
    accepted_records: list[tuple[int, dict[str, Any]]] = []
    excluded_candidates: list[dict[str, Any]] = []
    matched_exclusion_indexes: set[int] = set()
    for source_index, record in enumerate(records):
        exclusion = exclusion_by_source_index.get(source_index)
        if exclusion is None:
            accepted_records.append((source_index, record))
            continue
        observed = {
            "source_index": source_index,
            "split": record["split"],
            "video_id": record["video_id"],
            "class_id": record["class_id"],
            "label": record["label"],
            "template": record["template"],
            "placeholders": list(record["placeholders"]),
            "reason": exclusion.reason,
        }
        if observed != exclusion.manifest_dict():
            raise ValueError(
                f"source candidate {source_index} differs from frozen exclusion identity"
            )
        excluded_candidates.append(observed)
        matched_exclusion_indexes.add(source_index)
    if enforce_counts and matched_exclusion_indexes != set(exclusion_by_source_index):
        raise ValueError("complete source census does not contain every frozen exclusion")

    candidates = [
        Candidate(index=index, source_index=source_index, **record).manifest_dict()
        for index, (source_index, record) in enumerate(accepted_records)
    ]
    split_counts = {
        split: sum(row["split"] == split for row in candidates)
        for split in ("train", "validation")
    }
    if enforce_counts and (
        split_counts
        != {
            "train": config.expected_train_candidates,
            "validation": config.expected_validation_candidates,
        }
        or len(candidates) != config.expected_full_candidates
        or len(excluded_candidates) != config.expected_excluded_candidates
    ):
        raise ValueError("accepted/excluded population differs from frozen policy")
    inventory = {
        "schema_version": "task-365-candidate-inventory/2",
        "task": {"id": config.task_id, "name": config.task_name},
        "source_dataset": config.source_dataset,
        "eligible_splits": ["train", "validation"],
        "excluded_splits": ["test"],
        "annotation_sha256": annotation_sha256,
        "template_count": len(classes),
        "index_policy": INDEX_POLICY,
        "source_split_counts": source_split_counts,
        "source_candidate_count": len(records),
        "split_counts": split_counts,
        "excluded_candidate_count": len(excluded_candidates),
        "excluded_candidates": excluded_candidates,
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    inventory["inventory_sha256"] = canonical_sha256(inventory)
    return inventory


def candidates_from_inventory(
    value: dict[str, Any],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
    enforce_counts: bool = False,
) -> tuple[Candidate, ...]:
    config.validate()
    digest = value.get("inventory_sha256")
    digest_input = dict(value)
    digest_input.pop("inventory_sha256", None)
    if not isinstance(digest, str) or canonical_sha256(digest_input) != digest:
        raise ValueError("candidate inventory digest is invalid")
    rows = value.get("candidates")
    exclusions = value.get("excluded_candidates")
    if (
        value.get("schema_version") != "task-365-candidate-inventory/2"
        or value.get("task")
        != {"id": config.task_id, "name": config.task_name}
        or value.get("source_dataset") != config.source_dataset
        or value.get("eligible_splits") != ["train", "validation"]
        or value.get("excluded_splits") != ["test"]
        or not isinstance(value.get("template_count"), int)
        or value["template_count"] <= 0
        or value.get("index_policy") != INDEX_POLICY
        or not isinstance(rows, list)
        or not isinstance(exclusions, list)
    ):
        raise ValueError("candidate inventory identity or rows are invalid")
    annotation_sha256 = value.get("annotation_sha256")
    if (
        not isinstance(annotation_sha256, dict)
        or set(annotation_sha256) != {"labels.json", "train.json", "validation.json"}
        or any(
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in annotation_sha256.values()
        )
    ):
        raise ValueError("candidate inventory annotation identity is invalid")
    candidates: list[Candidate] = []
    for expected_index, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or set(row)
            != {
                "index",
                "source_index",
                "split",
                "video_id",
                "label",
                "template",
                "placeholders",
                "class_id",
                "source_relative_path",
            }
            or row.get("index") != expected_index
            or not isinstance(row.get("source_index"), int)
            or row["source_index"] < 0
        ):
            raise ValueError("candidate inventory index order is invalid")
        candidate = Candidate(
            index=expected_index,
            source_index=row["source_index"],
            split=str(row["split"]),
            video_id=str(row["video_id"]),
            label=str(row["label"]),
            template=str(row["template"]),
            placeholders=tuple(row["placeholders"]),
            class_id=int(row["class_id"]),
        )
        if candidate.manifest_dict() != row:
            raise ValueError("candidate inventory row is not canonical")
        candidates.append(candidate)

    exclusion_keys = {
        "source_index",
        "split",
        "video_id",
        "class_id",
        "label",
        "template",
        "placeholders",
        "reason",
    }
    for row in exclusions:
        if (
            not isinstance(row, dict)
            or set(row) != exclusion_keys
            or not isinstance(row.get("source_index"), int)
            or row["source_index"] < 0
            or not isinstance(row.get("placeholders"), list)
            or not row["placeholders"]
            or row.get("reason") != "action-label-exceeds-four-line-card-limit"
        ):
            raise ValueError("candidate inventory exclusion row is invalid")

    source_candidate_count = value.get("source_candidate_count")
    accepted_source_indexes = [candidate.source_index for candidate in candidates]
    excluded_source_indexes = [row["source_index"] for row in exclusions]
    combined_source_indexes = accepted_source_indexes + excluded_source_indexes
    if (
        not isinstance(source_candidate_count, int)
        or source_candidate_count < 0
        or value.get("candidate_count") != len(candidates)
        or value.get("excluded_candidate_count") != len(exclusions)
        or len(combined_source_indexes) != len(set(combined_source_indexes))
        or sorted(combined_source_indexes) != list(range(source_candidate_count))
        or accepted_source_indexes != sorted(accepted_source_indexes)
        or excluded_source_indexes != sorted(excluded_source_indexes)
    ):
        raise ValueError("candidate inventory source coverage is invalid")
    accepted_split_counts = {
        split: sum(candidate.split == split for candidate in candidates)
        for split in ("train", "validation")
    }
    source_split_counts = {
        split: accepted_split_counts[split]
        + sum(row["split"] == split for row in exclusions)
        for split in ("train", "validation")
    }
    all_video_ids = [candidate.video_id for candidate in candidates] + [
        str(row["video_id"]) for row in exclusions
    ]
    if (
        value.get("split_counts") != accepted_split_counts
        or value.get("source_split_counts") != source_split_counts
        or len(all_video_ids) != len(set(all_video_ids))
        or any(
            candidate.split not in {"train", "validation"}
            for candidate in candidates
        )
        or any(row["split"] not in {"train", "validation"} for row in exclusions)
    ):
        raise ValueError("candidate inventory split/video coverage is invalid")
    if enforce_counts and (
        source_candidate_count != config.expected_source_candidates
        or value["template_count"] != config.expected_templates
        or len(candidates) != config.expected_full_candidates
        or len(exclusions) != config.expected_excluded_candidates
        or accepted_split_counts
        != {
            "train": config.expected_train_candidates,
            "validation": config.expected_validation_candidates,
        }
        or source_split_counts
        != {
            "train": config.expected_train_source_records,
            "validation": config.expected_validation_source_records,
        }
        or exclusions
        != [item.manifest_dict() for item in EXCLUDED_SOURCE_CANDIDATES]
    ):
        raise ValueError("candidate inventory differs from frozen Full policy")
    return tuple(candidates)
