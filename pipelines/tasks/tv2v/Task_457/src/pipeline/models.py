"""Typed Task 457 candidate records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .config import TASK_ID, TASK_NAME, build_prompt


def _string_tuple(value: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return tuple(value)


def _int_tuple(value: object, *, field: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{field} must be a list of integers")
    return tuple(value)


def _collision_pairs(value: object, *, field: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of object-ID pairs")
    pairs: list[tuple[int, int]] = []
    for index, raw_pair in enumerate(value):
        pair = _int_tuple(raw_pair, field=f"{field}[{index}]")
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError(f"{field}[{index}] must contain two distinct object IDs")
        pairs.append(tuple(sorted(pair)))
    return tuple(pairs)


@dataclass(frozen=True)
class ObjectProperty:
    object_id: int
    color: str
    material: str
    shape: str

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> ObjectProperty:
        if set(value) != {"object_id", "color", "material", "shape"}:
            raise ValueError("object_property record has unexpected fields")
        item = cls(
            object_id=int(value["object_id"]),
            color=str(value["color"]),
            material=str(value["material"]),
            shape=str(value["shape"]),
        )
        if item.object_id < 0 or not all((item.color, item.material, item.shape)):
            raise ValueError("object_property record is invalid")
        return item

    def record(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "color": self.color,
            "material": self.material,
            "shape": self.shape,
        }

    @property
    def label(self) -> str:
        return f"#{self.object_id} {self.color} {self.material} {self.shape}"


@dataclass(frozen=True)
class Choice:
    choice_id: int
    text: str
    program: tuple[str, ...]
    answer: str
    referenced_object_ids: tuple[int, ...]
    event_object_ids: tuple[int, int]

    @property
    def is_correct(self) -> bool:
        return self.answer == "correct"

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> Choice:
        expected = {
            "choice_id",
            "choice",
            "program",
            "answer",
            "referenced_object_ids",
            "event_object_ids",
        }
        if set(value) != expected:
            raise ValueError("choice record has unexpected fields")
        item = cls(
            choice_id=int(value["choice_id"]),
            text=str(value["choice"]),
            program=_string_tuple(value["program"], field="choice.program"),
            answer=str(value["answer"]),
            referenced_object_ids=_int_tuple(
                value["referenced_object_ids"],
                field="choice.referenced_object_ids",
            ),
            event_object_ids=_int_tuple(
                value["event_object_ids"],
                field="choice.event_object_ids",
            ),
        )
        if (
            item.choice_id < 0
            or not item.text.strip()
            or not item.program
            or item.answer not in {"correct", "wrong"}
            or tuple(sorted(set(item.referenced_object_ids)))
            != item.referenced_object_ids
            or len(item.event_object_ids) != 2
            or tuple(sorted(set(item.event_object_ids))) != item.event_object_ids
            or not set(item.event_object_ids).issubset(item.referenced_object_ids)
        ):
            raise ValueError("choice record is invalid")
        return item

    def record(self) -> dict[str, Any]:
        return {
            "choice_id": self.choice_id,
            "choice": self.text,
            "program": list(self.program),
            "answer": self.answer,
            "referenced_object_ids": list(self.referenced_object_ids),
            "event_object_ids": list(self.event_object_ids),
        }


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    scene_index: int
    video_filename: str
    video_relative_path: str
    annotation_relative_path: str
    question_id: int
    question: str
    question_program: tuple[str, ...]
    choices: tuple[Choice, ...]
    removed_object_id: int
    affected_object_ids: tuple[int, ...]
    object_properties: tuple[ObjectProperty, ...]
    observed_collision_count: int
    observed_collision_pairs: tuple[tuple[int, int], ...]
    questions_sha256: str
    annotation_sha256: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def prompt(self) -> str:
        return build_prompt(self.question, [item.text for item in self.choices])

    @property
    def source_sample_id(self) -> str:
        return (
            f"CLEVRER/{self.split}/scene/{self.scene_index:05d}/"
            f"question/{self.question_id}"
        )

    @property
    def asks_what_will_not_happen(self) -> bool:
        """Return whether the official question negates event membership."""

        return self.question_program[-1] == "negate"

    def event_happens(self, choice: Choice) -> bool:
        """Normalize an official choice answer to positive event truth."""

        if choice not in self.choices:
            raise ValueError("choice does not belong to candidate")
        return choice.is_correct != self.asks_what_will_not_happen

    def canonical_event_label(self, choice: Choice) -> str:
        """Return the stable full object names for one collision choice."""

        if choice not in self.choices:
            raise ValueError("choice does not belong to candidate")
        properties = {item.object_id: item for item in self.object_properties}
        left, right = (properties[object_id] for object_id in choice.event_object_ids)
        return f"{left.label} <-> {right.label}"

    def observed_event_happens(self, choice: Choice) -> bool:
        """Return whether the choice pair collides in the observed source clip."""

        if choice not in self.choices:
            raise ValueError("choice does not belong to candidate")
        return choice.event_object_ids in self.observed_collision_pairs

    def counterfactual_delta(self, choice: Choice) -> bool:
        """Return whether official what-if truth differs from observed membership."""

        return self.event_happens(choice) != self.observed_event_happens(choice)

    def removed_to_event_graph_distance(self, choice: Choice) -> int | None:
        """Measure visible collision-graph distance without claiming causality."""

        if choice not in self.choices:
            raise ValueError("choice does not belong to candidate")
        targets = set(choice.event_object_ids)
        if self.removed_object_id in targets:
            return 0
        adjacency: dict[int, set[int]] = {}
        for left, right in self.observed_collision_pairs:
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)
        frontier = {self.removed_object_id}
        visited = set(frontier)
        distance = 0
        while frontier:
            distance += 1
            frontier = {
                neighbor
                for object_id in frontier
                for neighbor in adjacency.get(object_id, set())
                if neighbor not in visited
            }
            if frontier & targets:
                return distance
            visited.update(frontier)
        return None

    def visible_interaction_topology(self, choice: Choice) -> str:
        distance = self.removed_to_event_graph_distance(choice)
        if distance == 0:
            return "removed-object-is-event-endpoint"
        if distance == 1:
            return "direct-visible"
        if distance is not None:
            return "multi-hop-visible"
        return "disconnected-visible"

    @property
    def removed_object_observed_collision_count(self) -> int:
        return sum(
            self.removed_object_id in pair for pair in self.observed_collision_pairs
        )

    @property
    def counterfactual_delta_count(self) -> int:
        return sum(self.counterfactual_delta(choice) for choice in self.choices)

    @property
    def direct_visible_choice_count(self) -> int:
        return sum(
            self.visible_interaction_topology(choice) == "direct-visible"
            for choice in self.choices
        )

    @property
    def multi_hop_visible_choice_count(self) -> int:
        return sum(
            self.visible_interaction_topology(choice) == "multi-hop-visible"
            for choice in self.choices
        )

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> Candidate:
        expected = {
            "index",
            "sample_id",
            "split",
            "scene_index",
            "video_filename",
            "video_relative_path",
            "annotation_relative_path",
            "question_id",
            "question",
            "question_program",
            "choices",
            "removed_object_id",
            "affected_object_ids",
            "object_properties",
            "observed_collision_count",
            "observed_collision_pairs",
            "removed_object_observed_collision_count",
            "counterfactual_delta_count",
            "choice_removed_observed_graph_distances",
            "direct_visible_choice_count",
            "multi_hop_visible_choice_count",
            "questions_sha256",
            "annotation_sha256",
        }
        if set(value) != expected:
            raise ValueError("candidate record has unexpected fields")
        raw_choices = value["choices"]
        raw_objects = value["object_properties"]
        if not isinstance(raw_choices, list) or not isinstance(raw_objects, list):
            raise ValueError("candidate choices/object_properties must be lists")
        item = cls(
            index=int(value["index"]),
            split=str(value["split"]),
            scene_index=int(value["scene_index"]),
            video_filename=str(value["video_filename"]),
            video_relative_path=str(value["video_relative_path"]),
            annotation_relative_path=str(value["annotation_relative_path"]),
            question_id=int(value["question_id"]),
            question=str(value["question"]),
            question_program=_string_tuple(
                value["question_program"], field="candidate.question_program"
            ),
            choices=tuple(Choice.from_record(choice) for choice in raw_choices),
            removed_object_id=int(value["removed_object_id"]),
            affected_object_ids=_int_tuple(
                value["affected_object_ids"], field="candidate.affected_object_ids"
            ),
            object_properties=tuple(
                ObjectProperty.from_record(record) for record in raw_objects
            ),
            observed_collision_count=int(value["observed_collision_count"]),
            observed_collision_pairs=_collision_pairs(
                value["observed_collision_pairs"],
                field="candidate.observed_collision_pairs",
            ),
            questions_sha256=str(value["questions_sha256"]),
            annotation_sha256=str(value["annotation_sha256"]),
        )
        item.validate()
        if value["sample_id"] != item.sample_id:
            raise ValueError("candidate sample_id does not match its index")
        if (
            value["removed_object_observed_collision_count"]
            != item.removed_object_observed_collision_count
        ):
            raise ValueError("candidate removed-object collision count differs")
        if value["counterfactual_delta_count"] != item.counterfactual_delta_count:
            raise ValueError("candidate counterfactual delta count differs")
        if value["choice_removed_observed_graph_distances"] != [
            item.removed_to_event_graph_distance(choice) for choice in item.choices
        ]:
            raise ValueError("candidate visible graph distances differ")
        if value["direct_visible_choice_count"] != item.direct_visible_choice_count:
            raise ValueError("candidate direct visible choice count differs")
        if (
            value["multi_hop_visible_choice_count"]
            != item.multi_hop_visible_choice_count
        ):
            raise ValueError("candidate multi-hop visible choice count differs")
        return item

    def validate(self) -> None:
        if self.index < 0 or self.split not in {"train", "validation"}:
            raise ValueError("candidate identity is invalid")
        if self.scene_index < 0 or self.question_id < 0:
            raise ValueError("candidate scene/question identity is invalid")
        if not self.video_filename.endswith(".mp4"):
            raise ValueError("candidate video filename is invalid")
        if not all(
            (
                self.video_relative_path,
                self.annotation_relative_path,
                self.question.strip(),
                self.question_program,
                self.choices,
                self.questions_sha256,
                self.annotation_sha256,
            )
        ):
            raise ValueError("candidate required field is empty")
        if len(self.choices) > 4:
            raise ValueError("renderer supports at most four official choices")
        negate_positions = [
            index
            for index, operation in enumerate(self.question_program)
            if operation == "negate"
        ]
        if negate_positions not in ([], [len(self.question_program) - 1]):
            raise ValueError("question negate must be absent or terminal")
        choice_ids = [item.choice_id for item in self.choices]
        if choice_ids != sorted(choice_ids) or len(choice_ids) != len(set(choice_ids)):
            raise ValueError("candidate choices are not in unique choice_id order")
        if tuple(sorted(set(self.affected_object_ids))) != self.affected_object_ids:
            raise ValueError("affected object IDs are not canonical")
        if len(self.affected_object_ids) > 6:
            raise ValueError("renderer supports at most six affected objects")
        if self.removed_object_id not in self.affected_object_ids:
            raise ValueError("removed object must be part of the affected set")
        if self.observed_collision_count < 0:
            raise ValueError("observed collision count is invalid")
        object_ids = [item.object_id for item in self.object_properties]
        if object_ids != sorted(object_ids) or len(object_ids) != len(set(object_ids)):
            raise ValueError("object properties are not in unique ID order")
        if not set(self.affected_object_ids).issubset(object_ids):
            raise ValueError("affected object property is missing")
        if len(self.observed_collision_pairs) != self.observed_collision_count:
            raise ValueError("observed collision rows/count differ")
        if any(
            not set(pair).issubset(object_ids) for pair in self.observed_collision_pairs
        ):
            raise ValueError("observed collision references an absent object")
        for choice in self.choices:
            if not set(choice.event_object_ids).issubset(object_ids):
                raise ValueError("choice event references an absent object")

    def record(self) -> dict[str, Any]:
        self.validate()
        return {
            "index": self.index,
            "sample_id": self.sample_id,
            "split": self.split,
            "scene_index": self.scene_index,
            "video_filename": self.video_filename,
            "video_relative_path": self.video_relative_path,
            "annotation_relative_path": self.annotation_relative_path,
            "question_id": self.question_id,
            "question": self.question,
            "question_program": list(self.question_program),
            "choices": [item.record() for item in self.choices],
            "removed_object_id": self.removed_object_id,
            "affected_object_ids": list(self.affected_object_ids),
            "object_properties": [item.record() for item in self.object_properties],
            "observed_collision_count": self.observed_collision_count,
            "observed_collision_pairs": [
                list(pair) for pair in self.observed_collision_pairs
            ],
            "removed_object_observed_collision_count": (
                self.removed_object_observed_collision_count
            ),
            "counterfactual_delta_count": self.counterfactual_delta_count,
            "choice_removed_observed_graph_distances": [
                self.removed_to_event_graph_distance(choice) for choice in self.choices
            ],
            "direct_visible_choice_count": self.direct_visible_choice_count,
            "multi_hop_visible_choice_count": self.multi_hop_visible_choice_count,
            "questions_sha256": self.questions_sha256,
            "annotation_sha256": self.annotation_sha256,
        }
