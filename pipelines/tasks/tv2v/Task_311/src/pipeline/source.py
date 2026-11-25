"""Official NExT-OE annotation parsing and deterministic K=3 selection."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    CAUSAL_TYPES,
    ELIGIBLE_TYPES,
    EXPECTED_CAUSAL_TEMPORAL_ROWS,
    EXPECTED_CANDIDATES,
    EXPECTED_DUPLICATE_QUESTION_ROWS,
    EXPECTED_ELIGIBLE_VIDEOS,
    EXPECTED_OFFICIAL_ROWS,
    EXPECTED_OFFICIAL_VIDEOS,
    EXPECTED_POST_EXCLUSION_ROWS,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TYPE_COUNTS,
    MAX_ANSWER_WORDS,
    MAX_QUESTIONS_PER_VIDEO,
    OFFICIAL_FILE_SHA256,
    QUESTION_TYPE_LABELS,
    SPLIT_ORDER,
    TASK_ID,
    TASK_NAME,
    TEMPORAL_TYPES,
)
from .source_screening import SourceScreening


CSV_FIELDS = [
    "video",
    "frame_count",
    "width",
    "height",
    "question",
    "answer",
    "qid",
    "type",
]


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_question_key(question: str) -> str:
    return " ".join(question.split()).casefold()


@dataclass(frozen=True)
class AnnotationRow:
    split: str
    source_line: int
    video_id: str
    frame_count: int
    width: int
    height: int
    question: str
    answer: str
    qid: int
    question_type: str

    @property
    def question_family(self) -> str:
        return "causal" if self.question_type in CAUSAL_TYPES else "temporal"

    @property
    def source_annotation_id(self) -> str:
        return f"{self.split}/{self.video_id}/qid-{self.qid}/line-{self.source_line}"


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    annotation: AnnotationRow
    vidor_relative_id: str
    video_path: Path

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def split(self) -> str:
        return self.annotation.split

    @property
    def video_id(self) -> str:
        return self.annotation.video_id

    @property
    def source_sample_id(self) -> str:
        return self.annotation.source_annotation_id

    @property
    def source_member(self) -> str:
        return f"NExTVideo/{self.vidor_relative_id}.mp4"


class NExTQASource:
    def __init__(
        self,
        dataset_root: str | Path,
        *,
        require_official_counts: bool = True,
        require_media: bool = True,
        source_screening: SourceScreening | None = None,
    ):
        self.root = Path(dataset_root)
        self.require_official_counts = require_official_counts
        self.require_media = require_media
        self.source_screening = source_screening
        self.oe_root = self.root / "annotations" / "NExT-OE"
        self.map_path = (
            self.root / "annotations" / "NExT-QA" / "map_vid_vidorID.json"
        )
        self.video_root = self.root / "NExTVideo"
        self._cache: tuple[tuple[Candidate, ...], dict[str, Any]] | None = None

    def _verify_source_files(self) -> dict[str, str]:
        paths = {
            f"annotations/NExT-OE/{split}.csv": self.oe_root / f"{split}.csv"
            for split in SPLIT_ORDER
        }
        paths["annotations/NExT-QA/map_vid_vidorID.json"] = self.map_path
        observed: dict[str, str] = {}
        for relative, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Official source file is missing: {path}")
            observed[relative] = sha256_file(path)
            expected = OFFICIAL_FILE_SHA256[relative]
            if self.require_official_counts and observed[relative] != expected:
                raise ValueError(
                    f"Official source digest mismatch for {relative}: "
                    f"{observed[relative]} != {expected}"
                )
        return observed

    def _read_rows(self) -> tuple[AnnotationRow, ...]:
        rows: list[AnnotationRow] = []
        seen_video_split: dict[str, str] = {}
        for split in SPLIT_ORDER:
            path = self.oe_root / f"{split}.csv"
            with path.open("r", encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != CSV_FIELDS:
                    raise ValueError(
                        f"Unexpected NExT-OE columns in {path}: {reader.fieldnames}"
                    )
                for source_line, raw in enumerate(reader, start=2):
                    if set(raw) != set(CSV_FIELDS):
                        raise ValueError(f"Malformed row at {split}:{source_line}")
                    values = {key: value.strip() for key, value in raw.items()}
                    if not all(values.values()):
                        raise ValueError(f"Empty field at {split}:{source_line}")
                    if any(
                        character in values["question"] + values["answer"]
                        for character in "\r\n"
                    ):
                        raise ValueError(f"Multiline QA at {split}:{source_line}")
                    for field in ("video", "frame_count", "width", "height", "qid"):
                        if not values[field].isdigit():
                            raise ValueError(
                                f"Non-integer {field} at {split}:{source_line}"
                            )
                    video_id = values["video"]
                    prior_split = seen_video_split.get(video_id)
                    if prior_split is not None and prior_split != split:
                        raise ValueError(
                            f"Video crosses official splits: {video_id} "
                            f"({prior_split}, {split})"
                        )
                    seen_video_split[video_id] = split
                    rows.append(
                        AnnotationRow(
                            split=split,
                            source_line=source_line,
                            video_id=video_id,
                            frame_count=int(values["frame_count"]),
                            width=int(values["width"]),
                            height=int(values["height"]),
                            question=values["question"],
                            answer=values["answer"],
                            qid=int(values["qid"]),
                            question_type=values["type"],
                        )
                    )
        if self.require_official_counts and len(rows) != EXPECTED_OFFICIAL_ROWS:
            raise ValueError(
                f"Expected {EXPECTED_OFFICIAL_ROWS} official QA rows; found {len(rows)}"
            )
        return tuple(rows)

    def _load_map(self) -> dict[str, str]:
        value = json.loads(self.map_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not value:
            raise ValueError("map_vid_vidorID.json must be a non-empty object")
        result: dict[str, str] = {}
        for video_id, relative in value.items():
            if (
                not isinstance(video_id, str)
                or not video_id.isdigit()
                or not isinstance(relative, str)
                or relative.count("/") != 1
                or relative.startswith("/")
                or relative.endswith("/")
                or ".." in relative.split("/")
            ):
                raise ValueError(f"Unsafe or malformed VidOR mapping: {video_id!r}")
            result[video_id] = relative
        return result

    @staticmethod
    def _sort_key(row: AnnotationRow) -> tuple[int, int]:
        return row.qid, row.source_line

    def _scan(self) -> tuple[tuple[Candidate, ...], dict[str, Any]]:
        if self._cache is not None:
            return self._cache
        source_digests = self._verify_source_files()
        all_rows = self._read_rows()
        video_map = self._load_map()
        all_video_ids = {row.video_id for row in all_rows}
        if self.require_official_counts and len(all_video_ids) != EXPECTED_OFFICIAL_VIDEOS:
            raise ValueError(
                f"Expected {EXPECTED_OFFICIAL_VIDEOS} official videos; "
                f"found {len(all_video_ids)}"
            )
        missing_map = sorted(all_video_ids - set(video_map), key=int)
        if missing_map:
            raise ValueError(f"Video IDs missing from VidOR map: {missing_map[:8]}")
        if self.source_screening is not None:
            screened_ids = set(self.source_screening.records_by_video_id)
            if screened_ids != all_video_ids:
                raise ValueError("Source-screening video census differs from annotations")
            for video_id in all_video_ids:
                relative = video_map[video_id]
                record = self.source_screening.record_for(video_id)
                if record["logical_member"] != f"NExTVideo/{relative}.mp4":
                    raise ValueError(
                        f"Source-screening VidOR mapping differs for {video_id}"
                    )

        descriptive = tuple(row for row in all_rows if row.question_type not in ELIGIBLE_TYPES)
        causal_temporal = tuple(row for row in all_rows if row.question_type in ELIGIBLE_TYPES)
        if self.require_official_counts and len(causal_temporal) != EXPECTED_CAUSAL_TEMPORAL_ROWS:
            raise ValueError("Official causal/temporal row count changed")
        too_long = tuple(
            row for row in causal_temporal if len(row.answer.split()) > MAX_ANSWER_WORDS
        )
        length_eligible = tuple(
            row for row in causal_temporal if len(row.answer.split()) <= MAX_ANSWER_WORDS
        )

        by_question: dict[tuple[str, str, str], list[AnnotationRow]] = defaultdict(list)
        for row in length_eligible:
            by_question[(row.split, row.video_id, normalized_question_key(row.question))].append(row)
        duplicate_groups = {
            key: tuple(group)
            for key, group in by_question.items()
            if len(group) > 1
        }
        duplicate_rows = {
            (row.split, row.source_line)
            for group in duplicate_groups.values()
            for row in group
        }
        unique_question_rows = tuple(
            row
            for row in length_eligible
            if (row.split, row.source_line) not in duplicate_rows
        )
        if self.require_official_counts:
            if len(duplicate_rows) != EXPECTED_DUPLICATE_QUESTION_ROWS:
                raise ValueError("Exact-question duplicate census changed")
            if len(unique_question_rows) != EXPECTED_POST_EXCLUSION_ROWS:
                raise ValueError("Post-exclusion eligible row count changed")

        source_text_excluded_rows: tuple[AnnotationRow, ...] = ()
        selection_eligible_rows = unique_question_rows
        if self.source_screening is not None:
            eligible_video_ids = self.source_screening.eligible_video_ids
            source_text_excluded_rows = tuple(
                row
                for row in unique_question_rows
                if row.video_id not in eligible_video_ids
            )
            selection_eligible_rows = tuple(
                row for row in unique_question_rows if row.video_id in eligible_video_ids
            )

        split_index = {name: index for index, name in enumerate(SPLIT_ORDER)}
        ordered_rows = sorted(
            selection_eligible_rows,
            key=lambda row: (
                split_index[row.split],
                int(row.video_id),
                row.qid,
                row.source_line,
            ),
        )
        selected_rows: list[AnnotationRow] = []
        for _, iterator in itertools.groupby(
            ordered_rows,
            key=lambda row: (row.split, row.video_id),
        ):
            group = list(iterator)
            causal = [row for row in group if row.question_type in CAUSAL_TYPES]
            temporal = [row for row in group if row.question_type in TEMPORAL_TYPES]
            selected: list[AnnotationRow] = []
            if causal:
                selected.append(causal[0])
            if temporal:
                selected.append(temporal[0])
            for row in group:
                if row not in selected and len(selected) < MAX_QUESTIONS_PER_VIDEO:
                    selected.append(row)
            selected_rows.extend(sorted(selected, key=self._sort_key))

        candidates: list[Candidate] = []
        for ordinal, row in enumerate(selected_rows):
            relative = video_map[row.video_id]
            video_path = self.root / "NExTVideo" / f"{relative}.mp4"
            if self.require_media and not video_path.is_file():
                raise FileNotFoundError(f"Official NExTVideo is missing: {video_path}")
            candidates.append(
                Candidate(
                    ordinal=ordinal,
                    annotation=row,
                    vidor_relative_id=relative,
                    video_path=video_path,
                )
            )

        split_counts = dict(sorted(Counter(row.split for row in selected_rows).items()))
        type_counts = dict(
            sorted(Counter(row.question_type for row in selected_rows).items())
        )
        selected_video_ids = {(row.split, row.video_id) for row in selected_rows}
        if self.require_official_counts and self.source_screening is None:
            if len(candidates) != EXPECTED_CANDIDATES:
                raise ValueError(
                    f"Expected {EXPECTED_CANDIDATES} candidates; found {len(candidates)}"
                )
            if len(selected_video_ids) != EXPECTED_ELIGIBLE_VIDEOS:
                raise ValueError("Eligible-video census changed")
            if split_counts != EXPECTED_SPLIT_COUNTS:
                raise ValueError(f"Split census changed: {split_counts}")
            if type_counts != EXPECTED_TYPE_COUNTS:
                raise ValueError(f"Type census changed: {type_counts}")

        selection_rows = [
            {
                "split": row.split,
                "video_id": row.video_id,
                "qid": row.qid,
                "source_line": row.source_line,
                "question_type": row.question_type,
                "question": row.question,
                "answer": row.answer,
            }
            for row in selected_rows
        ]
        report: dict[str, Any] = {
            "schema": "task311-nextqa-source-inventory/1",
            "official_qa_rows": len(all_rows),
            "official_video_count": len(all_video_ids),
            "causal_temporal_rows": len(causal_temporal),
            "causal_temporal_fraction": round(len(causal_temporal) / len(all_rows), 8),
            "descriptive_excluded_rows": len(descriptive),
            "answer_too_long_excluded_rows": len(too_long),
            "duplicate_question_groups": len(duplicate_groups),
            "duplicate_question_excluded_rows": len(duplicate_rows),
            "post_exclusion_rows": len(unique_question_rows),
            "source_text_screening_applied": self.source_screening is not None,
            "source_text_excluded_rows": len(source_text_excluded_rows),
            "post_source_screening_rows": len(selection_eligible_rows),
            "candidate_count": len(candidates),
            "eligible_video_count": len(selected_video_ids),
            "videos_without_candidate": len(all_video_ids) - len(selected_video_ids),
            "split_counts": split_counts,
            "question_family_counts": dict(
                sorted(Counter(row.question_family for row in selected_rows).items())
            ),
            "question_type_counts": type_counts,
            "answer_word_counts": dict(
                sorted(Counter(len(row.answer.split()) for row in selected_rows).items())
            ),
            "questions_per_video_counts": dict(
                sorted(
                    Counter(
                        Counter(
                            (row.split, row.video_id) for row in selected_rows
                        ).values()
                    ).items()
                )
            ),
            "source_file_sha256": source_digests,
            "selection_rule": (
                "Within each official split/video, sort by numeric qid then 2-based "
                "official CSV source line; take earliest causal and earliest temporal "
                "when present, then fill earliest remaining rows to fixed K=3; output "
                "train,val,test then numeric video,qid,source line. Exclude descriptive, "
                "answers over 8 whitespace words, and every row in an exact normalized-"
                "question duplicate group before source-text screening and K selection."
            ),
            "group_key": "official split plus NExT-QA video ID",
            "selection_sha256": hashlib.sha256(_canonical_bytes(selection_rows)).hexdigest(),
            "duplicate_question_exclusions": [
                {
                    "split": key[0],
                    "video_id": key[1],
                    "normalized_question": key[2],
                    "rows": [
                        {
                            "source_line": row.source_line,
                            "qid": row.qid,
                            "question_type": row.question_type,
                            "question": row.question,
                            "answer": row.answer,
                        }
                        for row in sorted(group, key=self._sort_key)
                    ],
                }
                for key, group in sorted(
                    duplicate_groups.items(),
                    key=lambda item: (
                        split_index[item[0][0]],
                        int(item[0][1]),
                        item[0][2],
                    ),
                )
            ],
            "answer_length_exclusions": [
                {
                    "source_annotation_id": row.source_annotation_id,
                    "question_type": row.question_type,
                    "question": row.question,
                    "answer": row.answer,
                    "answer_words": len(row.answer.split()),
                }
                for row in too_long
            ],
            "question_type_labels": QUESTION_TYPE_LABELS,
        }
        if self.source_screening is not None:
            report["source_text_screening"] = {
                "status": "PASS",
                "generation_commit": self.source_screening.generation_commit,
                "raw_inventory_sha256": (
                    self.source_screening.raw_inventory_sha256
                ),
                "screening_config_sha256": (
                    self.source_screening.screening_config_sha256
                ),
                "screening_sha256": self.source_screening.screening_sha256,
                "eligible_video_count": len(
                    self.source_screening.eligible_video_ids
                ),
                "excluded_video_count": len(
                    self.source_screening.excluded_video_ids
                ),
            }
        report["inventory_sha256"] = hashlib.sha256(_canonical_bytes(report)).hexdigest()
        self._cache = tuple(candidates), report
        return self._cache

    def candidates(self) -> tuple[Candidate, ...]:
        return self._scan()[0]

    def inventory_report(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._scan()[1], ensure_ascii=False))

    def screening_record(self, video_id: str) -> dict[str, Any] | None:
        if self.source_screening is None:
            return None
        return json.loads(
            json.dumps(self.source_screening.record_for(video_id), ensure_ascii=False)
        )
