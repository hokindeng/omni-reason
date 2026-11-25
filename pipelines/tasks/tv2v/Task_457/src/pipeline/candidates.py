"""Official CLEVRER parsing and deterministic Task 457 candidate census."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .config import DEFAULT_CONFIG, SPLIT_ORDER, PipelineConfig
from .models import Candidate, Choice, ObjectProperty

QUESTION_FILES = {
    "train": "materialized/questions/train.json",
    "validation": "materialized/questions/validation.json",
}
ATTRIBUTE_OPERATORS = {
    "filter_color": "color",
    "filter_material": "material",
    "filter_shape": "shape",
}
NO_ARGUMENT_OPERATORS = {"objects", "events", "all_events", "unseen_events"}
ONE_ARGUMENT_OPERATORS = {
    "unique",
    "count",
    "exist",
    "negate",
    "filter_start",
    "filter_end",
    "query_color",
    "query_material",
    "query_shape",
    "query_frame",
    "query_object",
    "counterfact_events",
    "get_counterfact",
}
TWO_ARGUMENT_OPERATORS = {
    "belong_to",
    "filter_resting",
    "filter_moving",
    "filter_stationary",
    "filter_in",
    "filter_out",
    "filter_collision",
    "filter_order",
    "filter_before",
    "filter_after",
    "query_direction",
    "query_collision_partner",
    "filter_ancestor",
    "filter_counterfact",
}


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _program(value: object, *, field: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ValueError(f"{field} must be a non-empty list of strings")
    return tuple(value)


@dataclass(frozen=True)
class AbstractValue:
    kind: str
    object_ids: frozenset[int] = frozenset()
    literal: str | None = None


@dataclass(frozen=True)
class ProgramAnalysis:
    referenced_object_ids: tuple[int, ...]
    removed_object_ids: tuple[int, ...]


def analyze_program(
    tokens: Sequence[str], object_properties: Sequence[ObjectProperty]
) -> ProgramAnalysis:
    """Interpret only object-selection semantics; never execute dataset code."""
    objects = {item.object_id: item for item in object_properties}
    stack: list[AbstractValue] = []
    referenced: set[int] = set()
    removed: set[int] = set()

    def pop() -> AbstractValue:
        return stack.pop() if stack else AbstractValue("unknown")

    for token in tokens:
        if token == "<START>":
            continue
        if token in {"<END>", "<NULL>"}:
            break
        if token not in (
            NO_ARGUMENT_OPERATORS
            | ONE_ARGUMENT_OPERATORS
            | TWO_ARGUMENT_OPERATORS
            | set(ATTRIBUTE_OPERATORS)
        ):
            stack.append(AbstractValue("literal", literal=token))
            continue
        if token == "objects":
            stack.append(AbstractValue("objects", frozenset(objects)))
            continue
        if token in {"events", "all_events", "unseen_events"}:
            stack.append(AbstractValue("events"))
            continue
        if token in ATTRIBUTE_OPERATORS:
            literal = pop()
            candidates = pop()
            attribute = ATTRIBUTE_OPERATORS[token]
            if candidates.kind == "objects" and literal.literal is not None:
                selected = frozenset(
                    object_id
                    for object_id in candidates.object_ids
                    if getattr(objects[object_id], attribute) == literal.literal
                )
                stack.append(AbstractValue("objects", selected))
            else:
                stack.append(AbstractValue("unknown"))
            continue
        if token == "unique":
            value = pop()
            if value.kind == "objects" and len(value.object_ids) == 1:
                referenced.update(value.object_ids)
                stack.append(AbstractValue("object", value.object_ids))
            else:
                stack.append(AbstractValue("unknown"))
            continue
        if token in {"counterfact_events", "get_counterfact"}:
            value = pop()
            if value.kind == "object" and len(value.object_ids) == 1:
                removed.update(value.object_ids)
                referenced.update(value.object_ids)
            stack.append(AbstractValue("counterfactual", value.object_ids))
            continue
        if token in TWO_ARGUMENT_OPERATORS:
            right = pop()
            left = pop()
            object_ids = left.object_ids | right.object_ids
            if token in {
                "filter_collision",
                "query_collision_partner",
                "filter_counterfact",
            }:
                referenced.update(object_ids)
            if token == "filter_counterfact":
                removed.update(right.object_ids)
            result_kind = (
                "events"
                if token.startswith("filter_") or token == "query_collision_partner"
                else "unknown"
            )
            stack.append(AbstractValue(result_kind, object_ids))
            continue
        if token in ONE_ARGUMENT_OPERATORS:
            value = pop()
            referenced.update(value.object_ids)
            stack.append(AbstractValue("unknown", value.object_ids))
            continue
        raise AssertionError(f"unhandled program operator: {token}")

    return ProgramAnalysis(
        referenced_object_ids=tuple(sorted(referenced)),
        removed_object_ids=tuple(sorted(removed)),
    )


def _source_index(root: Path, *, suffix: str) -> dict[str, dict[str, tuple[Path, ...]]]:
    result: dict[str, dict[str, tuple[Path, ...]]] = {}
    for split in sorted(QUESTION_FILES, key=SPLIT_ORDER.__getitem__):
        kind = "videos" if suffix == ".mp4" else "annotations"
        split_root = root / "materialized" / kind / split
        if not split_root.is_dir():
            raise FileNotFoundError(split_root)
        provisional: dict[str, list[Path]] = {}
        for item in split_root.rglob(f"*{suffix}"):
            if item.is_file():
                provisional.setdefault(item.name, []).append(item)
        result[split] = {
            name: tuple(sorted(paths)) for name, paths in provisional.items()
        }
    return result


def _indexed_unique(
    index: Mapping[str, tuple[Path, ...]], filename: str, *, split: str
) -> Path:
    matches = index.get(filename, ())
    if len(matches) != 1:
        raise ValueError(
            f"expected one {split}/{filename} source, observed {len(matches)}"
        )
    return matches[0]


def _object_properties(annotation: Mapping[str, Any]) -> tuple[ObjectProperty, ...]:
    raw = annotation.get("object_property")
    if not isinstance(raw, list) or not raw:
        raise ValueError("annotation object_property is missing")
    result = tuple(
        sorted(
            (ObjectProperty.from_record(item) for item in raw),
            key=lambda item: item.object_id,
        )
    )
    if len({item.object_id for item in result}) != len(result):
        raise ValueError("annotation object IDs are duplicated")
    return result


def _observed_collision_pairs(
    collisions: Sequence[object],
) -> tuple[tuple[int, int], ...]:
    """Parse the exact two-object pairs from official observed collisions."""

    result: list[tuple[int, int]] = []
    for index, collision in enumerate(collisions):
        if not isinstance(collision, Mapping):
            raise ValueError(f"collision[{index}] is not an object")
        raw_pair = collision.get("object_ids")
        if (
            not isinstance(raw_pair, list)
            or len(raw_pair) != 2
            or not all(
                isinstance(object_id, int) and not isinstance(object_id, bool)
                for object_id in raw_pair
            )
            or raw_pair[0] == raw_pair[1]
        ):
            raise ValueError(f"collision[{index}].object_ids is not a distinct ID pair")
        result.append(tuple(sorted(raw_pair)))
    return tuple(result)


def _candidate_for_question(
    *,
    split: str,
    scene: Mapping[str, Any],
    question: Mapping[str, Any],
    annotation_path: Path,
    video_path: Path,
    raw_root: Path,
    questions_sha256: str,
) -> Candidate:
    scene_index = int(scene["scene_index"])
    video_filename = str(scene["video_filename"])
    annotation = _load_json(annotation_path)
    if int(annotation.get("scene_index", -1)) != scene_index:
        raise ValueError("annotation scene_index differs")
    if str(annotation.get("video_filename", "")) != video_filename:
        raise ValueError("annotation video_filename differs")
    properties = _object_properties(annotation)
    collisions = annotation.get("collision")
    if not isinstance(collisions, list):
        raise ValueError("annotation collision rows are missing")
    observed_collision_pairs = _observed_collision_pairs(collisions)
    question_program = _program(question.get("program"), field="question.program")
    raw_choices = question.get("choices")
    if not isinstance(raw_choices, list) or not 1 <= len(raw_choices) <= 4:
        raise ValueError("counterfactual choices must contain one through four rows")

    removed: set[int] = set()
    choices: list[Choice] = []
    affected: set[int] = set()
    for raw_choice in sorted(raw_choices, key=lambda item: int(item["choice_id"])):
        choice_program = _program(raw_choice.get("program"), field="choice.program")
        answer = str(raw_choice.get("answer", ""))
        if answer not in {"correct", "wrong"}:
            raise ValueError("choice answer is not official correct/wrong")
        event_analysis = analyze_program(choice_program, properties)
        if len(event_analysis.referenced_object_ids) != 2:
            raise ValueError("choice program does not resolve one collision pair")
        analysis = analyze_program(choice_program + question_program, properties)
        removed.update(analysis.removed_object_ids)
        affected.update(analysis.referenced_object_ids)
        choices.append(
            Choice(
                choice_id=int(raw_choice["choice_id"]),
                text=" ".join(str(raw_choice["choice"]).split()),
                program=choice_program,
                answer=answer,
                referenced_object_ids=analysis.referenced_object_ids,
                event_object_ids=event_analysis.referenced_object_ids,
            )
        )
    if len(removed) != 1:
        raise ValueError(
            "counterfactual program does not resolve exactly one removed object"
        )
    affected.update(removed)
    if len(affected) < 2:
        raise ValueError("counterfactual program does not resolve an affected object")
    object_ids = {item.object_id for item in properties}
    if not affected.issubset(object_ids):
        raise ValueError("program references an object absent from annotation")

    candidate = Candidate(
        index=0,
        split=split,
        scene_index=scene_index,
        video_filename=video_filename,
        video_relative_path=video_path.relative_to(raw_root).as_posix(),
        annotation_relative_path=annotation_path.relative_to(raw_root).as_posix(),
        question_id=int(question["question_id"]),
        question=" ".join(str(question["question"]).split()),
        question_program=question_program,
        choices=tuple(choices),
        removed_object_id=next(iter(removed)),
        affected_object_ids=tuple(sorted(affected)),
        object_properties=properties,
        observed_collision_count=len(collisions),
        observed_collision_pairs=observed_collision_pairs,
        questions_sha256=questions_sha256,
        annotation_sha256=sha256_file(annotation_path),
    )
    candidate.validate()
    return candidate


def build_candidates(
    raw_root: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[list[Candidate], dict[str, Any]]:
    config.validate()
    root = Path(raw_root).resolve()
    exclusions: Counter[str] = Counter()
    provisional: list[Candidate] = []
    source_scene_counts: dict[str, int] = {}
    annotation_index = _source_index(root, suffix=".json")
    video_index = _source_index(root, suffix=".mp4")

    for split in sorted(QUESTION_FILES, key=SPLIT_ORDER.__getitem__):
        questions_path = root / QUESTION_FILES[split]
        if not questions_path.is_file():
            raise FileNotFoundError(questions_path)
        questions_sha256 = sha256_file(questions_path)
        scenes = _load_json(questions_path)
        if not isinstance(scenes, list):
            raise ValueError(f"{split} question file must contain a list")
        source_scene_counts[split] = len(scenes)
        for scene in scenes:
            if not isinstance(scene, dict):
                exclusions["invalid-scene-record"] += 1
                continue
            try:
                scene_index = int(scene["scene_index"])
                video_filename = str(scene["video_filename"])
                expected_range = (
                    range(0, 10000) if split == "train" else range(10000, 15000)
                )
                if scene_index not in expected_range:
                    raise ValueError("scene_index is outside the official split range")
                if video_filename != f"video_{scene_index:05d}.mp4":
                    raise ValueError(
                        "video_filename differs from official scene naming"
                    )
                annotation_filename = f"annotation_{scene_index:05d}.json"
                annotation_path = _indexed_unique(
                    annotation_index[split], annotation_filename, split=split
                )
                video_path = _indexed_unique(
                    video_index[split], video_filename, split=split
                )
                raw_questions = scene.get("questions")
                if not isinstance(raw_questions, list):
                    raise ValueError("scene questions are missing")
                counterfactual = sorted(
                    (
                        item
                        for item in raw_questions
                        if isinstance(item, dict)
                        and item.get("question_type") == "counterfactual"
                    ),
                    key=lambda item: int(item["question_id"]),
                )
                selected: Candidate | None = None
                for question in counterfactual:
                    try:
                        selected = _candidate_for_question(
                            split=split,
                            scene=scene,
                            question=question,
                            annotation_path=annotation_path,
                            video_path=video_path,
                            raw_root=root,
                            questions_sha256=questions_sha256,
                        )
                    except (KeyError, TypeError, ValueError):
                        exclusions["invalid-counterfactual-program-or-label"] += 1
                        continue
                    break
                if selected is None:
                    exclusions["no-eligible-counterfactual-question"] += 1
                    continue
                provisional.append(selected)
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                exclusions["source-join-failed"] += 1

    provisional.sort(
        key=lambda item: (
            SPLIT_ORDER[item.split],
            item.scene_index,
            item.question_id,
        )
    )
    candidates = [
        Candidate(**{**item.__dict__, "index": index})
        for index, item in enumerate(provisional)
    ]
    if not candidates:
        raise ValueError("candidate census is empty")
    if len({(item.split, item.scene_index) for item in candidates}) != len(candidates):
        raise ValueError("candidate census contains repeated source videos")
    if [item.sample_id for item in candidates] != [
        f"Task_457_clevrer_counterfactual_event_visualization_{index:09d}"
        for index in range(len(candidates))
    ]:
        raise AssertionError("candidate IDs are not continuous")
    report = {
        "source_scene_counts": source_scene_counts,
        "candidate_count": len(candidates),
        "candidate_split_counts": dict(
            sorted(Counter(item.split for item in candidates).items())
        ),
        "observed_collision_count_distribution": dict(
            sorted(
                Counter(item.observed_collision_count for item in candidates).items()
            )
        ),
        "removed_object_observed_collision_count_distribution": dict(
            sorted(
                Counter(
                    item.removed_object_observed_collision_count for item in candidates
                ).items()
            )
        ),
        "counterfactual_delta_count_distribution": dict(
            sorted(
                Counter(item.counterfactual_delta_count for item in candidates).items()
            )
        ),
        "direct_visible_choice_count_distribution": dict(
            sorted(
                Counter(item.direct_visible_choice_count for item in candidates).items()
            )
        ),
        "multi_hop_visible_choice_count_distribution": dict(
            sorted(
                Counter(
                    item.multi_hop_visible_choice_count for item in candidates
                ).items()
            )
        ),
        "excluded_scene_counts": dict(sorted(exclusions.items())),
        "unique_source_video_count": len(candidates),
        "grouping": "one-lowest-eligible-question-id-per-split-scene",
    }
    return candidates, report


def inventory_document(
    candidates: Iterable[Candidate], report: Mapping[str, Any]
) -> dict[str, Any]:
    records = [item.record() for item in candidates]
    value = {
        "schema_version": "task457-candidate-inventory/2",
        "task": {
            "id": "Task_457",
            "name": "clevrer_counterfactual_event_visualization",
            "modality": "v2v",
        },
        "raw_snapshot": "config/2026-09-05_raw-snapshot.json",
        "report": dict(report),
        "candidates": records,
    }
    value["candidate_inventory_sha256"] = canonical_json_sha256(value)
    return value


def load_candidate_inventory(
    path: str | Path,
) -> tuple[dict[str, Any], list[Candidate]]:
    value = _load_json(Path(path))
    if not isinstance(value, dict):
        raise ValueError("candidate inventory must be an object")
    if value.get("schema_version") != "task457-candidate-inventory/2":
        raise ValueError("candidate inventory schema is invalid")
    digest = value.get("candidate_inventory_sha256")
    unsigned = dict(value)
    unsigned.pop("candidate_inventory_sha256", None)
    if digest != canonical_json_sha256(unsigned):
        raise ValueError("candidate inventory digest mismatch")
    records = value.get("candidates")
    if not isinstance(records, list):
        raise ValueError("candidate inventory candidates must be a list")
    candidates = [Candidate.from_record(item) for item in records]
    if [item.index for item in candidates] != list(range(len(candidates))):
        raise ValueError("candidate inventory indices are not continuous")
    if int(value.get("report", {}).get("candidate_count", -1)) != len(candidates):
        raise ValueError("candidate inventory count mismatch")
    return value, candidates


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None,
    selected_indices: Sequence[int],
) -> list[Candidate]:
    if not candidates:
        raise ValueError("candidate inventory is empty")
    if num_samples is not None and selected_indices:
        raise ValueError("first-N and explicit-index selection are mutually exclusive")
    if num_samples is not None:
        if num_samples <= 0 or num_samples > len(candidates):
            raise ValueError("first-N selection is out of range")
        return list(candidates[:num_samples])
    if selected_indices:
        if list(selected_indices) != sorted(set(selected_indices)):
            raise ValueError("explicit candidate indices must be sorted and unique")
        if selected_indices[0] < 0 or selected_indices[-1] >= len(candidates):
            raise ValueError("explicit candidate index is out of range")
        return [candidates[index] for index in selected_indices]
    return list(candidates)
