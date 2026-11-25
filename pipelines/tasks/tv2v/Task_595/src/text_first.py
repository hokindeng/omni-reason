"""Deterministically reorder admitted Manim timelines into text then mathematics.

The source prompt and source-code binding remain unchanged.  This module only
builds the trusted render script.  It fails closed when a timeline cannot be
partitioned without guessing.
"""

from __future__ import annotations

import ast
import copy
import re
from dataclasses import dataclass


ORDER_POLICY = "text-first-math-second-v1"
MARKER_PREFIX = "__TASK595_TEXT_PHASE_END__="
TEXT_CONSTRUCTORS = {"Text", "MarkupText", "Paragraph", "Title"}
MATH_TEXT_CONSTRUCTORS = {"Tex", "MathTex"}
GROUP_CONSTRUCTORS = {"VGroup", "Group"}
ANIMATION_CONSTRUCTORS = {
    "Write", "FadeIn", "Create", "DrawBorderThenFill", "GrowFromCenter",
    "GrowFromEdge", "GrowArrow", "AddTextLetterByLetter",
}
NONADDITIVE_ANIMATIONS = {
    "FadeOut", "Uncreate", "Transform", "ReplacementTransform",
    "TransformMatchingTex", "TransformMatchingShapes",
}
TIMELINE_METHODS = {"play", "add", "wait", "remove", "clear"}


class TextFirstTransformError(ValueError):
    pass


@dataclass(frozen=True)
class ObjectInfo:
    kinds: frozenset[str]
    components: tuple["ObjectInfo", ...] = ()


@dataclass(frozen=True)
class TextFirstProgram:
    code: str
    scene_class: str
    text_base_expressions: tuple[str, ...]
    source_play_calls: int
    text_play_calls: int
    math_play_calls: int


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    return node.func.attr if isinstance(node.func, ast.Attribute) else None


def _timeline_method(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    receiver = node.func.value
    if isinstance(receiver, ast.Name) and receiver.id == "self":
        return node.func.attr
    return None


def _contains_timeline(node: ast.AST) -> bool:
    return any(_timeline_method(child) in TIMELINE_METHODS for child in ast.walk(node))


class _Partitioner:
    def __init__(self) -> None:
        self.objects: dict[str, ObjectInfo] = {}
        self.base_nodes: list[ast.expr] = []
        self._base_keys: set[str] = set()
        self.source_play_calls = 0
        self.text_play_calls = 0
        self.math_play_calls = 0

    def info(self, node: ast.AST, aliases: dict[str, tuple[ObjectInfo, ast.expr]] | None = None) -> ObjectInfo:
        aliases = aliases or {}
        if isinstance(node, ast.Name):
            if node.id in aliases:
                return aliases[node.id][0]
            return self.objects.get(node.id, ObjectInfo(frozenset()))
        if isinstance(node, ast.Starred):
            return self.info(node.value, aliases)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            parts = tuple(self.info(item, aliases) for item in node.elts)
            return ObjectInfo(frozenset().union(*(part.kinds for part in parts)), parts)
        if isinstance(node, ast.ListComp):
            return self.info(node.elt, aliases)
        if isinstance(node, ast.Subscript):
            base = self.info(node.value, aliases)
            index = node.slice.value if isinstance(node.slice, ast.Constant) else None
            if isinstance(index, int) and base.components and -len(base.components) <= index < len(base.components):
                return base.components[index]
            return ObjectInfo(base.kinds)
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if isinstance(node.func, ast.Name):
                if name in TEXT_CONSTRUCTORS:
                    return ObjectInfo(frozenset({"text"}))
                if name in MATH_TEXT_CONSTRUCTORS:
                    return ObjectInfo(frozenset({"math"}))
                if name in GROUP_CONSTRUCTORS:
                    parts = tuple(self.info(arg, aliases) for arg in node.args)
                    return ObjectInfo(frozenset().union(*(part.kinds for part in parts)), parts)
                # Other Manim constructors are mathematical/diagram objects.
                return ObjectInfo(frozenset({"math"}))
            # Fluent layout/copy calls preserve the receiver's object identity.
            return self.info(node.func.value, aliases)
        if isinstance(node, ast.IfExp):
            left, right = self.info(node.body, aliases), self.info(node.orelse, aliases)
            return ObjectInfo(left.kinds | right.kinds)
        return ObjectInfo(frozenset())

    def bind_prelude(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(statement, ast.Assign):
                value_info = self.info(statement.value)
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        self.objects[target.id] = value_info
            elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                if statement.value is not None:
                    self.objects[statement.target.id] = self.info(statement.value)

    def _parts(self, node: ast.expr, aliases: dict[str, tuple[ObjectInfo, ast.expr]]) -> tuple[list[ast.expr], list[ast.expr]]:
        info = self.info(node, aliases)
        if info.kinds == {"text"}:
            return [copy.deepcopy(node)], []
        if info.kinds == {"math"}:
            return [], [copy.deepcopy(node)]
        if info.kinds != {"text", "math"}:
            raise TextFirstTransformError(f"cannot classify animation target: {ast.unparse(node)}")
        if isinstance(node, ast.Name) and info.components:
            text: list[ast.expr] = []
            math: list[ast.expr] = []
            for index, component in enumerate(info.components):
                target = ast.Subscript(copy.deepcopy(node), ast.Constant(index), ast.Load())
                if component.kinds == {"text"}:
                    text.append(target)
                elif component.kinds == {"math"}:
                    math.append(target)
                else:
                    raise TextFirstTransformError("nested mixed groups are not safely partitionable")
            return text, math
        raise TextFirstTransformError(f"mixed target lacks explicit group members: {ast.unparse(node)}")

    def _record_base(self, node: ast.expr, aliases: dict[str, tuple[ObjectInfo, ast.expr]]) -> None:
        if isinstance(node, ast.Name) and node.id in aliases:
            node = aliases[node.id][1]
        key = ast.dump(node, include_attributes=False)
        if key not in self._base_keys:
            self._base_keys.add(key)
            self.base_nodes.append(copy.deepcopy(node))

    @staticmethod
    def _phase_keywords(call: ast.Call, split: bool) -> list[ast.keyword]:
        keywords = copy.deepcopy(call.keywords)
        if not split:
            return keywords
        runtime = next((item for item in keywords if item.arg == "run_time"), None)
        if runtime is None:
            keywords.append(ast.keyword(arg="run_time", value=ast.Constant(0.5)))
        else:
            runtime.value = ast.BinOp(runtime.value, ast.Div(), ast.Constant(2))
        return keywords

    def _animation_parts(
        self,
        node: ast.expr,
        aliases: dict[str, tuple[ObjectInfo, ast.expr]],
    ) -> tuple[list[ast.expr], list[ast.expr]]:
        if not isinstance(node, ast.Call):
            raise TextFirstTransformError("play arguments must be explicit animation calls")
        name = _call_name(node)
        if name in NONADDITIVE_ANIMATIONS:
            target = node.args[0] if node.args else None
            if target is not None and "text" in self.info(target, aliases).kinds:
                raise TextFirstTransformError("non-additive text animation has ambiguous final text state")
        if name not in ANIMATION_CONSTRUCTORS | NONADDITIVE_ANIMATIONS or not node.args:
            raise TextFirstTransformError(f"unsupported animation constructor: {name}")
        text_targets, math_targets = self._parts(node.args[0], aliases)

        def rebuild(target: ast.expr) -> ast.Call:
            rebuilt = copy.deepcopy(node)
            rebuilt.args[0] = target
            return rebuilt

        text = [rebuild(target) for target in text_targets]
        math = [rebuild(target) for target in math_targets]
        for target in text_targets:
            self._record_base(target, aliases)
        return text, math

    def _play(
        self,
        call: ast.Call,
        aliases: dict[str, tuple[ObjectInfo, ast.expr]],
    ) -> tuple[ast.stmt | None, ast.stmt | None]:
        self.source_play_calls += 1
        text_args: list[ast.expr] = []
        math_args: list[ast.expr] = []
        for argument in call.args:
            text, math = self._animation_parts(argument, aliases)
            text_args.extend(text)
            math_args.extend(math)
        split = bool(text_args and math_args)

        def statement(args: list[ast.expr], phase: str) -> ast.stmt | None:
            if not args:
                return None
            if phase == "text":
                self.text_play_calls += 1
            else:
                self.math_play_calls += 1
            rebuilt = ast.Call(copy.deepcopy(call.func), args, self._phase_keywords(call, split))
            return ast.Expr(rebuilt)

        return statement(text_args, "text"), statement(math_args, "math")

    def split_statements(
        self,
        statements: list[ast.stmt],
        aliases: dict[str, tuple[ObjectInfo, ast.expr]] | None = None,
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        aliases = dict(aliases or {})
        text: list[ast.stmt] = []
        math: list[ast.stmt] = []
        last_phases: set[str] = set()
        for statement in statements:
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                call = statement.value
                method = _timeline_method(call)
                if method == "play":
                    text_statement, math_statement = self._play(call, aliases)
                    if text_statement is not None:
                        text.append(text_statement)
                    if math_statement is not None:
                        math.append(math_statement)
                    last_phases = {
                        phase for phase, value in (("text", text_statement), ("math", math_statement))
                        if value is not None
                    }
                    continue
                if method == "add":
                    text_args: list[ast.expr] = []
                    math_args: list[ast.expr] = []
                    for argument in call.args:
                        t_parts, m_parts = self._parts(argument, aliases)
                        text_args.extend(t_parts)
                        math_args.extend(m_parts)
                    if text_args:
                        text.append(ast.Expr(ast.Call(copy.deepcopy(call.func), text_args, [])))
                        for target in text_args:
                            self._record_base(target, aliases)
                    if math_args:
                        math.append(ast.Expr(ast.Call(copy.deepcopy(call.func), math_args, [])))
                    last_phases = ({"text"} if text_args else set()) | ({"math"} if math_args else set())
                    continue
                if method == "wait":
                    if not last_phases:
                        raise TextFirstTransformError("wait appears before a classified animation")
                    destination = math if "math" in last_phases else text
                    destination.append(copy.deepcopy(statement))
                    continue
                if method in {"remove", "clear"}:
                    raise TextFirstTransformError("remove/clear timeline operations are not additive")
            if isinstance(statement, ast.For):
                iterator_info = self.info(statement.iter, aliases)
                loop_aliases = dict(aliases)
                if isinstance(statement.target, ast.Name):
                    loop_aliases[statement.target.id] = (iterator_info, copy.deepcopy(statement.iter))
                text_body, math_body = self.split_statements(statement.body, loop_aliases)
                if statement.orelse:
                    raise TextFirstTransformError("for-else timelines are unsupported")
                if text_body:
                    text.append(ast.For(copy.deepcopy(statement.target), copy.deepcopy(statement.iter), text_body, []))
                if math_body:
                    math.append(ast.For(copy.deepcopy(statement.target), copy.deepcopy(statement.iter), math_body, []))
                last_phases = ({"text"} if text_body else set()) | ({"math"} if math_body else set())
                continue
            raise TextFirstTransformError(
                f"unsupported statement after timeline start: {ast.unparse(statement)}"
            )
        return text, math


def transform_text_first_math_second(code: str, scene_class: str) -> TextFirstProgram:
    tree = ast.parse(code)
    scenes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == scene_class
    ]
    if len(scenes) != 1:
        raise TextFirstTransformError("expected the admitted Scene class exactly once")
    construct = next(
        (node for node in scenes[0].body if isinstance(node, ast.FunctionDef) and node.name == "construct"),
        None,
    )
    if construct is None:
        raise TextFirstTransformError("Scene has no construct method")
    first_timeline = next(
        (index for index, statement in enumerate(construct.body) if _contains_timeline(statement)),
        None,
    )
    if first_timeline is None:
        raise TextFirstTransformError("Scene has no animation timeline")
    prelude = copy.deepcopy(construct.body[:first_timeline])
    timeline = construct.body[first_timeline:]
    partitioner = _Partitioner()
    partitioner.bind_prelude(prelude)
    text_statements, math_statements = partitioner.split_statements(timeline)
    if not text_statements or not math_statements:
        raise TextFirstTransformError("Scene must contain both text and mathematical animation phases")
    if not partitioner.base_nodes:
        raise TextFirstTransformError("text phase has no persistent base objects")

    marker = ast.parse(
        f'print("{MARKER_PREFIX}" + repr(float(self.renderer.time)))'
    ).body[0]
    # A short stable hold makes the Input endpoint and Target start exactly the
    # same text-only canvas at 30 FPS.
    input_hold = ast.parse("self.wait(0.5)").body[0]
    # Manim may quantize a one-frame wait away.  A half-second lead guarantees
    # that Target opens on the completed text canvas before mathematics starts.
    target_lead = ast.parse("self.wait(0.5)").body[0]
    construct.body = prelude + text_statements + [input_hold, marker, target_lead] + math_statements
    ast.fix_missing_locations(tree)
    transformed = ast.unparse(tree).rstrip() + "\n"
    return TextFirstProgram(
        code=transformed,
        scene_class=scene_class,
        text_base_expressions=tuple(ast.unparse(node) for node in partitioner.base_nodes),
        source_play_calls=partitioner.source_play_calls,
        text_play_calls=partitioner.text_play_calls,
        math_play_calls=partitioner.math_play_calls,
    )


def parse_text_phase_end_seconds(logs: str) -> float:
    matches = re.findall(re.escape(MARKER_PREFIX) + r"([0-9]+(?:\.[0-9]+)?)", logs)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one text-phase marker, found {len(matches)}")
    value = float(matches[0])
    if value <= 0:
        raise ValueError("text-phase marker must be positive")
    return value
