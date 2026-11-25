"""Conservatively trace literal text passed to Manim scene display calls.

This inspects syntax only. It never imports or executes dataset-supplied code.
Unresolved displayed text is reported so callers can reject that source row.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any


TEXT_CONSTRUCTORS = {"Text", "MarkupText", "Tex", "MathTex", "Paragraph", "Title"}
GROUP_CONSTRUCTORS = {"VGroup", "Group", "VDict"}
ANIMATION_CONSTRUCTORS = {
    "Write", "FadeIn", "FadeOut", "Create", "Uncreate", "DrawBorderThenFill",
    "GrowFromCenter", "GrowFromEdge", "GrowArrow", "Transform",
    "ReplacementTransform", "TransformMatchingTex", "TransformMatchingShapes",
    "AnimationGroup", "LaggedStart", "Succession", "AddTextLetterByLetter",
}
MAX_STATIC_ITERATIONS = 200
UNKNOWN = object()


def _unique(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value.strip()))


@dataclass(frozen=True)
class DisplayText:
    values: tuple[str, ...] = ()
    unresolved: bool = False
    formula_values: tuple[str, ...] = ()

    def combine(self, other: "DisplayText") -> "DisplayText":
        return DisplayText(
            values=_unique(self.values + other.values),
            unresolved=self.unresolved or other.unresolved,
            formula_values=_unique(self.formula_values + other.formula_values),
        )


class _Analyzer:
    def __init__(self) -> None:
        self.constants: dict[str, Any] = {}
        self.objects: dict[str, DisplayText] = {}
        self.visible = DisplayText()

    def constant(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.constants.get(node.id, UNKNOWN)
        if isinstance(node, (ast.Tuple, ast.List)):
            parts = [self.constant(item) for item in node.elts]
            return tuple(parts) if all(item is not UNKNOWN for item in parts) else UNKNOWN
        if isinstance(node, ast.UnaryOp):
            value = self.constant(node.operand)
            if value is UNKNOWN:
                return UNKNOWN
            try:
                if isinstance(node.op, ast.USub):
                    return -value
                if isinstance(node.op, ast.UAdd):
                    return +value
                if isinstance(node.op, ast.Not):
                    return not value
            except (TypeError, ValueError):
                return UNKNOWN
        if isinstance(node, ast.BinOp):
            left, right = self.constant(node.left), self.constant(node.right)
            if left is UNKNOWN or right is UNKNOWN:
                return UNKNOWN
            try:
                if isinstance(node.op, ast.Add):
                    result = left + right
                elif isinstance(node.op, ast.Sub):
                    result = left - right
                elif isinstance(node.op, ast.Mult):
                    result = left * right
                elif isinstance(node.op, ast.Mod):
                    result = left % right
                elif isinstance(node.op, ast.FloorDiv):
                    result = left // right
                else:
                    return UNKNOWN
                return result if len(str(result)) <= 10_000 else UNKNOWN
            except (TypeError, ValueError, ZeroDivisionError):
                return UNKNOWN
        if isinstance(node, ast.IfExp):
            condition = self.constant(node.test)
            if condition is UNKNOWN:
                return UNKNOWN
            return self.constant(node.body if condition else node.orelse)
        if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
            left, right = self.constant(node.left), self.constant(node.comparators[0])
            if left is UNKNOWN or right is UNKNOWN:
                return UNKNOWN
            try:
                op = node.ops[0]
                if isinstance(op, ast.Eq):
                    return left == right
                if isinstance(op, ast.NotEq):
                    return left != right
                if isinstance(op, ast.Lt):
                    return left < right
                if isinstance(op, ast.LtE):
                    return left <= right
                if isinstance(op, ast.Gt):
                    return left > right
                if isinstance(op, ast.GtE):
                    return left >= right
            except (TypeError, ValueError):
                return UNKNOWN
        if isinstance(node, ast.Subscript):
            value, index = self.constant(node.value), self.constant(node.slice)
            if value is UNKNOWN or index is UNKNOWN:
                return UNKNOWN
            try:
                return value[index]
            except (IndexError, KeyError, TypeError):
                return UNKNOWN
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    value = self.constant(part.value)
                    if value is UNKNOWN:
                        return UNKNOWN
                    spec = self.constant(part.format_spec) if part.format_spec else ""
                    if spec is UNKNOWN:
                        return UNKNOWN
                    try:
                        parts.append(format(value, spec))
                    except (TypeError, ValueError):
                        return UNKNOWN
                else:
                    value = self.constant(part)
                    if not isinstance(value, str):
                        return UNKNOWN
                    parts.append(value)
            return "".join(parts)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            values = [self.constant(arg) for arg in node.args]
            if any(value is UNKNOWN for value in values) or node.keywords:
                return UNKNOWN
            name = node.func.id
            try:
                if name == "str" and len(values) == 1:
                    return str(values[0])
                if name == "int" and len(values) == 1:
                    return int(values[0])
                if name == "len" and len(values) == 1:
                    return len(values[0])
                if name == "range" and 1 <= len(values) <= 3:
                    result = range(*values)
                    return tuple(result) if len(result) <= MAX_STATIC_ITERATIONS else UNKNOWN
                if name == "enumerate" and len(values) == 1:
                    return tuple(enumerate(values[0]))
                if name == "zip" and values:
                    return tuple(zip(*values))
            except (TypeError, ValueError, OverflowError):
                return UNKNOWN
        return UNKNOWN

    def _text_call(self, node: ast.Call, constructor: str) -> DisplayText:
        if not node.args:
            return DisplayText((), True)
        parts = [self.constant(arg) for arg in node.args]
        if any(not isinstance(part, str) for part in parts):
            return DisplayText((), True)
        if constructor in {"Text", "MarkupText", "Title"}:
            return DisplayText(_unique((parts[0],)))
        if constructor == "Paragraph":
            return DisplayText(_unique(tuple(parts)))
        values = _unique(("".join(parts),))
        return DisplayText(values=values, formula_values=values)

    def object(self, node: ast.AST) -> DisplayText:
        if isinstance(node, ast.Name):
            return self.objects.get(node.id, DisplayText())
        if isinstance(node, ast.Starred):
            return self.object(node.value)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            result = DisplayText()
            for part in node.elts:
                result = result.combine(self.object(part))
            return result
        if isinstance(node, ast.Subscript):
            return self.object(node.value)
        if isinstance(node, ast.IfExp):
            condition = self.constant(node.test)
            if condition is not UNKNOWN:
                return self.object(node.body if condition else node.orelse)
            return self.object(node.body).combine(self.object(node.orelse))
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            generator = node.generators[0]
            iterable = self.constant(generator.iter)
            if isinstance(iterable, tuple) and len(iterable) <= MAX_STATIC_ITERATIONS:
                result = DisplayText()
                for item in iterable:
                    self._bind_constant(generator.target, item)
                    conditions = [self.constant(test) for test in generator.ifs]
                    if any(condition is UNKNOWN for condition in conditions):
                        return DisplayText((), True)
                    if all(conditions):
                        result = result.combine(self.object(node.elt))
                return result
            if isinstance(generator.iter, ast.Name):
                return self.objects.get(generator.iter.id, DisplayText((), True))
            return DisplayText((), True)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in TEXT_CONSTRUCTORS:
                    return self._text_call(node, name)
                if name in GROUP_CONSTRUCTORS | ANIMATION_CONSTRUCTORS:
                    result = DisplayText()
                    for arg in node.args:
                        result = result.combine(self.object(arg))
                    return result
                return DisplayText()
            if isinstance(node.func, ast.Attribute):
                receiver = self.object(node.func.value)
                if node.func.attr == "add":
                    for arg in node.args:
                        receiver = receiver.combine(self.object(arg))
                elif isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                    # A custom scene helper might create text we cannot inspect.
                    if node.func.attr not in {"play", "add", "wait", "remove", "clear"}:
                        return DisplayText((), True)
                return receiver
        return DisplayText()

    def _bind_constant(self, target: ast.AST, value: Any) -> None:
        if isinstance(target, ast.Name):
            if value is UNKNOWN:
                self.constants.pop(target.id, None)
            else:
                self.constants[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, tuple):
            if len(target.elts) == len(value):
                for part, item in zip(target.elts, value):
                    self._bind_constant(part, item)

    def _assign(self, target: ast.AST, constant: Any, obj: DisplayText) -> None:
        self._bind_constant(target, constant)
        if isinstance(target, ast.Name):
            self.objects[target.id] = obj
        elif isinstance(target, (ast.Tuple, ast.List)):
            for part in target.elts:
                self._assign(part, UNKNOWN, obj)

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign):
            constant, obj = self.constant(node.value), self.object(node.value)
            for target in node.targets:
                self._assign(target, constant, obj)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._assign(node.target, self.constant(node.value), self.object(node.value))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute):
                receiver = call.func.value
                if isinstance(receiver, ast.Name) and receiver.id == "self":
                    if call.func.attr in {"play", "add"}:
                        for arg in call.args:
                            self.visible = self.visible.combine(self.object(arg))
                elif isinstance(receiver, ast.Name) and call.func.attr in {"add", "append", "extend"}:
                    current = self.objects.get(receiver.id, DisplayText())
                    for arg in call.args:
                        current = current.combine(self.object(arg))
                    self.objects[receiver.id] = current
        elif isinstance(node, ast.For):
            iterable = self.constant(node.iter)
            if isinstance(iterable, tuple) and len(iterable) <= MAX_STATIC_ITERATIONS:
                for item in iterable:
                    self._bind_constant(node.target, item)
                    for statement in node.body:
                        self.statement(statement)
            elif isinstance(node.iter, ast.Name) and node.iter.id in self.objects:
                # A loop over a VGroup displays members that share its text inventory.
                self._bind_constant(node.target, UNKNOWN)
                if isinstance(node.target, ast.Name):
                    self.objects[node.target.id] = self.objects[node.iter.id]
                for statement in node.body:
                    self.statement(statement)
            else:
                self._bind_constant(node.target, UNKNOWN)
                for statement in node.body:
                    self.statement(statement)
                if any(
                    isinstance(child, ast.Call)
                    and (
                        isinstance(child.func, ast.Name)
                        and child.func.id in TEXT_CONSTRUCTORS
                        or isinstance(child.func, ast.Attribute)
                        and child.func.attr in {"play", "add"}
                    )
                    for child in ast.walk(node)
                ):
                    self.visible = self.visible.combine(DisplayText((), True))
            for statement in node.orelse:
                self.statement(statement)
        elif isinstance(node, ast.If):
            condition = self.constant(node.test)
            if condition is not UNKNOWN:
                branch = node.body if condition else node.orelse
                for statement in branch:
                    self.statement(statement)
            else:
                prior_visible = self.visible
                for statement in node.body + node.orelse:
                    self.statement(statement)
                if self.visible != prior_visible:
                    self.visible = self.visible.combine(DisplayText((), True))
        elif isinstance(node, (ast.With, ast.Try)):
            for statement in node.body:
                self.statement(statement)
            for statement in getattr(node, "orelse", ()):
                self.statement(statement)
            for statement in getattr(node, "finalbody", ()):
                self.statement(statement)


def extract_rendered_text(code: str) -> DisplayText:
    """Return distinct, statically confirmed text shown by one Scene class."""
    tree = ast.parse(code)
    scenes = [
        statement for statement in tree.body
        if isinstance(statement, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id.endswith("Scene") for base in statement.bases)
    ]
    if len(scenes) != 1:
        raise ValueError("expected exactly one Scene class")
    if any(
        isinstance(statement, ast.FunctionDef) and statement.name != "construct"
        for statement in scenes[0].body
    ):
        return DisplayText((), True)
    construct = next(
        (statement for statement in scenes[0].body
         if isinstance(statement, ast.FunctionDef) and statement.name == "construct"),
        None,
    )
    if construct is None:
        return DisplayText((), True)
    analyzer = _Analyzer()
    for statement in construct.body:
        analyzer.statement(statement)
    return analyzer.visible
