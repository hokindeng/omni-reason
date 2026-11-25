"""Official PlotQA pairing and deterministic quantitative-trace resolution."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .config import SUPPORTED_QIDS


class JSONNaNNormalizer:
    """Binary reader that changes bare non-standard NaN tokens to JSON null."""

    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.carry = b""
        self.in_string = False
        self.escaped = False
        self.eof = False

    def _convert(self, data: bytes, final: bool) -> bytes:
        limit = len(data) if final else max(0, len(data) - 2)
        output = bytearray()
        index = 0
        while index < limit:
            value = data[index]
            if self.in_string:
                output.append(value)
                if self.escaped:
                    self.escaped = False
                elif value == 0x5C:
                    self.escaped = True
                elif value == 0x22:
                    self.in_string = False
                index += 1
                continue
            if value == 0x22:
                self.in_string = True
                output.append(value)
                index += 1
            elif data[index:index + 3] == b"NaN":
                output.extend(b"null")
                index += 3
            else:
                output.append(value)
                index += 1
        self.carry = data[index:]
        return bytes(output)

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if self.eof:
            return b""
        while True:
            source = self.handle.read(size)
            if source:
                converted = self._convert(self.carry + source, final=False)
                if converted:
                    return converted
                continue
            self.eof = True
            return self._convert(self.carry, final=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_annotations(
    path: Path, requested_image_ids: set[int] | None = None
) -> tuple[dict[int, dict[str, Any]], int]:
    import ijson

    result: dict[int, dict[str, Any]] = {}
    total = 0
    with path.open("rb") as handle:
        for record in ijson.items(JSONNaNNormalizer(handle), "item", use_float=True):
            total += 1
            image_index = int(record["image_index"])
            if requested_image_ids is not None and image_index not in requested_image_ids:
                continue
            if image_index in result:
                raise ValueError(f"duplicate PlotQA annotation image_index {image_index}")
            result[image_index] = record
    return result, total


def load_qas(
    path: Path, requested_image_ids: set[int] | None = None
) -> tuple[dict[int, list[dict[str, Any]]], int, int]:
    import ijson

    result: dict[int, list[dict[str, Any]]] = {}
    seen_questions: set[int] = set()
    total = 0
    image_ids: set[int] = set()
    with path.open("rb") as handle:
        for record in ijson.items(JSONNaNNormalizer(handle), "qa_pairs.item", use_float=True):
            total += 1
            image_index = int(record["image_index"])
            image_ids.add(image_index)
            if requested_image_ids is not None and image_index not in requested_image_ids:
                continue
            if str(record.get("qid")) not in SUPPORTED_QIDS:
                continue
            question_id = int(record["question_id"])
            if question_id in seen_questions:
                raise ValueError(f"duplicate PlotQA question_id {question_id}")
            seen_questions.add(question_id)
            result.setdefault(image_index, []).append(record)
    return result, total, len(image_ids)


@dataclass(frozen=True)
class Operand:
    model: str
    category: str
    value: float
    bbox: dict[str, float]
    legend_bbox: dict[str, float]
    category_bbox: dict[str, float] | None


@dataclass(frozen=True)
class ReasoningTrace:
    operation: str
    operands: tuple[Operand, ...]
    answer: float
    expression: str


def _text(value: Any) -> str:
    return str(value).casefold().replace("\n", " ").strip()


def _unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _model_categories(annotation: dict[str, Any], model: dict[str, Any]) -> list[str]:
    if annotation["type"] in {"hbar_categorical", "vbar_categorical"}:
        return [str(value) for value in model["y"]]
    axis = annotation["general_figure_info"]["x_axis"]["major_labels"]["values"]
    unique_axis = _unique(str(value) for value in axis)
    if len(unique_axis) != len(model["x"]):
        raise ValueError("PlotQA x-axis label count does not match model point count")
    return unique_axis


def _model_values(annotation: dict[str, Any], model: dict[str, Any]) -> list[float]:
    key = "x" if annotation["type"] in {"hbar_categorical", "vbar_categorical"} else "y"
    result: list[float] = []
    for value in model[key]:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError("PlotQA operand value is missing or non-numeric") from error
        if not math.isfinite(numeric):
            raise ValueError("PlotQA operand value is not finite")
        result.append(numeric)
    return result


def _legend_bbox(annotation: dict[str, Any], model_name: str) -> dict[str, float]:
    for item in annotation["general_figure_info"].get("legend", {}).get("items", []):
        if _text(item.get("model")) == _text(model_name):
            bbox = item.get("preview", {}).get("bbox")
            if bbox:
                return {key: float(bbox[key]) for key in ("x", "y", "w", "h")}
    raise ValueError(f"legend swatch missing for model {model_name!r}")


def _category_bbox(annotation: dict[str, Any], category: str) -> dict[str, float] | None:
    axis_name = "y_axis" if annotation["type"] in {"hbar_categorical", "vbar_categorical"} else "x_axis"
    labels = annotation["general_figure_info"][axis_name]["major_labels"]
    for value, bbox in zip(labels["values"], labels["bboxes"]):
        if _text(value) == _text(category):
            return {key: float(bbox[key]) for key in ("x", "y", "w", "h")}
    return None


def _all_operands(annotation: dict[str, Any]) -> list[Operand]:
    result: list[Operand] = []
    for model in annotation["models"]:
        name = str(model["name"])
        categories = _model_categories(annotation, model)
        values = _model_values(annotation, model)
        boxes = model["bboxes"]
        if not (len(categories) == len(values) == len(boxes)):
            raise ValueError(f"PlotQA model arrays differ for {name!r}")
        for category, value, bbox in zip(categories, values, boxes):
            result.append(
                Operand(
                    model=name,
                    category=category,
                    value=value,
                    bbox={key: float(bbox[key]) for key in ("x", "y", "w", "h")},
                    legend_bbox=_legend_bbox(annotation, name),
                    category_bbox=_category_bbox(annotation, category),
                )
            )
    return result


def _ordered_mentions(question: str, values: Iterable[str]) -> list[str]:
    normalized = _text(question)
    positions = []
    for value in _unique(values):
        position = normalized.find(_text(value))
        if position >= 0:
            positions.append((position, value))
    positions.sort(key=lambda item: (item[0], -len(item[1])))
    return [value for _, value in positions]


def _select_model_names(question: str, operands: list[Operand]) -> list[str]:
    return _ordered_mentions(question, (op.model for op in operands))


def _select_categories(question: str, operands: list[Operand]) -> list[str]:
    return _ordered_mentions(question, (op.category for op in operands))


def _operand(operands: list[Operand], model: str, category: str) -> Operand:
    matches = [
        op for op in operands
        if _text(op.model) == _text(model) and _text(op.category) == _text(category)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one operand for {model!r}/{category!r}, got {len(matches)}")
    return matches[0]


def _format_number(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000_000:
        return f"{value / 1_000_000_000:.6g}B"
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.6g}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.6g}k"
    return f"{value:.7g}"


def _format_answer(value: float) -> str:
    if abs(value) >= 1_000:
        decimals = 0 if value.is_integer() else 2
        return f"{value:,.{decimals}f}"
    return f"{value:.7g}"


def _numeric_answer(qa: dict[str, Any]) -> float:
    answer = qa.get("answer")
    if isinstance(answer, bool):
        raise ValueError("boolean answers are not quantitative traces")
    try:
        value = float(answer)
    except (TypeError, ValueError) as error:
        raise ValueError("answer is not numeric") from error
    if not math.isfinite(value):
        raise ValueError("answer is not finite")
    return value


def resolve_trace(annotation: dict[str, Any], qa: dict[str, Any]) -> ReasoningTrace:
    """Resolve only auditable PlotQA templates; fail closed on ambiguity."""
    qid = str(qa.get("qid"))
    if qid not in SUPPORTED_QIDS:
        raise ValueError(f"unsupported PlotQA qid {qid!r}")
    question = str(qa["question_string"])
    answer = _numeric_answer(qa)
    operands = _all_operands(annotation)
    models = _select_model_names(question, operands)
    categories = _select_categories(question, operands)

    chosen: tuple[Operand, ...]
    operation: str
    symbol: str
    if qid in {"A5", "C5"}:
        if len(models) != 1 or len(categories) != 2:
            raise ValueError(f"{qid} requires one model and two categories")
        chosen = tuple(_operand(operands, models[0], category) for category in categories)
        operation, symbol = ("difference", "-") if qid == "A5" else ("ratio", "/")
    elif qid == "A6":
        if len(models) != 2 or len(categories) != 2:
            raise ValueError("A6 requires two models and two categories")
        chosen = (
            _operand(operands, models[0], categories[0]),
            _operand(operands, models[1], categories[1]),
        )
        operation, symbol = "difference", "-"
    elif qid == "A8":
        if len(models) != 2 or len(categories) != 1:
            raise ValueError("A8 requires two models and one category")
        chosen = tuple(_operand(operands, model, categories[0]) for model in models)
        operation, symbol = "difference", "-"
    elif qid == "A7":
        if len(models) != 1:
            raise ValueError("A7 requires one model")
        chosen = tuple(op for op in operands if _text(op.model) == _text(models[0]))
        operation, symbol = "average", "mean"
    elif qid in {"M4", "M5", "CD7"}:
        if len(models) != 1:
            raise ValueError(f"{qid} requires one model")
        model_ops = [op for op in operands if _text(op.model) == _text(models[0])]
        if qid == "M4":
            chosen = (max(model_ops, key=lambda item: item.value),)
            operation, symbol = "maximum", "max"
        elif qid == "M5":
            chosen = (min(model_ops, key=lambda item: item.value),)
            operation, symbol = "minimum", "min"
        else:
            chosen = (max(model_ops, key=lambda item: item.value), min(model_ops, key=lambda item: item.value))
            operation, symbol = "range", "-"
    else:
        raise AssertionError(qid)

    if operation == "average":
        computed = sum(item.value for item in chosen) / len(chosen)
        expression = f"mean({len(chosen)} highlighted values) -> {_format_answer(answer)}"
    elif operation == "maximum":
        computed = chosen[0].value
        expression = f"max -> {_format_answer(answer)}"
    elif operation == "minimum":
        computed = chosen[0].value
        expression = f"min -> {_format_answer(answer)}"
    else:
        if symbol == "/" and chosen[1].value == 0:
            raise ValueError("ratio denominator is zero")
        computed = (
            chosen[0].value - chosen[1].value
            if symbol == "-"
            else chosen[0].value / chosen[1].value
        )
        expression = (
            f"{_format_number(chosen[0].value)} {symbol} "
            f"{_format_number(chosen[1].value)} -> {_format_answer(answer)}"
        )
    if not math.isclose(computed, answer, rel_tol=1e-12, abs_tol=5e-4):
        raise ValueError(
            f"resolved {qid} trace disagrees with answer: computed={computed!r} answer={answer!r}"
        )
    return ReasoningTrace(operation, chosen, answer, expression)


def choose_qa(qas: Iterable[dict[str, Any]]) -> dict[str, Any]:
    by_qid: dict[str, list[dict[str, Any]]] = {}
    for qa in qas:
        by_qid.setdefault(str(qa.get("qid")), []).append(qa)
    for qid in SUPPORTED_QIDS:
        matches = by_qid.get(qid, [])
        if matches:
            return min(matches, key=lambda item: int(item["question_id"]))
    raise ValueError("plot has no supported quantitative QA")


def paired_records(
    annotations: dict[int, dict[str, Any]],
    qas: dict[int, list[dict[str, Any]]],
    requested: Iterable[tuple[int, int]] | None = None,
) -> Iterator[tuple[int, dict[str, Any], dict[str, Any], ReasoningTrace]]:
    pairs = list(requested) if requested is not None else None
    image_ids = [value[0] for value in pairs] if pairs is not None else sorted(annotations)
    requested_questions = {image_id: question_id for image_id, question_id in pairs or []}
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("requested PlotQA image IDs must be unique")
    for image_index in image_ids:
        if image_index not in annotations or image_index not in qas:
            raise ValueError(f"incomplete PNG/annotation/QA pairing for image {image_index}")
        if pairs is None:
            ordered = sorted(
                qas[image_index],
                key=lambda item: (
                    SUPPORTED_QIDS.index(str(item.get("qid"))),
                    int(item["question_id"]),
                ),
            )
            resolved = None
            for candidate in ordered:
                try:
                    resolved = (candidate, resolve_trace(annotations[image_index], candidate))
                    break
                except (TypeError, ValueError):
                    continue
            if resolved is None:
                continue
            qa, trace = resolved
        else:
            matches = [
                qa for qa in qas[image_index]
                if int(qa.get("question_id")) == requested_questions[image_index]
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"expected question_id {requested_questions[image_index]} for image {image_index}"
                )
            qa = matches[0]
            trace = resolve_trace(annotations[image_index], qa)
        yield image_index, annotations[image_index], qa, trace
