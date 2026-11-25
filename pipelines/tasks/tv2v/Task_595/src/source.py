from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from src.rendered_text import extract_rendered_text


ALLOWED_IMPORT_ROOTS = {"manim", "math", "numpy", "random"}
SCENE_BASES = {"Scene", "MovingCameraScene", "ThreeDScene", "ZoomedScene"}
BLOCKED_NAMES = {
    "eval", "exec", "open", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "help",
}
BLOCKED_ATTRIBUTES = {
    "system", "popen", "run", "call", "check_call", "check_output",
    "urlopen", "request", "get", "post", "connect", "add_sound", "open",
    "read_text", "read_bytes", "write_text", "write_bytes", "glob", "rglob",
    "iterdir", "walk", "listdir", "load", "loadtxt", "genfromtxt", "fromfile",
    "save", "savetxt", "tofile",
}
EXTERNAL_ASSET_CALLS = {"ImageMobject", "SVGMobject", "OpenGLImageMobject"}
RANDOM_CALLS = {"random", "rand", "randn", "randint", "uniform", "choice", "shuffle", "normal"}
PROMPT_POLICY = "continuation-target-formula-code-clean-v6"
PROMPT_PREFIX = "Continue the provided Manim-style math animation to match this visual specification:"
INPUT_TEXT_PREFIX = "The animation must contain text:"
INPUT_MARKER = re.compile(r"(?im)^[ \t]*Input:[ \t]*")
AUTHORING_VERB = re.compile(r"(?i)^(Create|Make|Generate|Write|Build|Animate)\s+")
UNVERIFIED_CONTEXT = re.compile(r"(?i)\bUse a simple context of\s+(.+?)\.(?:\s+|$)")
FORBIDDEN_PROMPT_CODE_TERMS = re.compile(
    r"(?i)\b(?:run_time|DropInEffect|DrawChars|arrange_clockwise|"
    r"Python code|Manim APIs?|Output code|code only|valid built-in Manim)\b"
)


@dataclass(frozen=True)
class PromptTransformation:
    action: str
    source: str
    result: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "action": self.action,
            "source": self.source,
            "result": self.result,
            "reason": self.reason,
        }


class PromptPolicyError(ValueError):
    def __init__(self, reason_code: str, message: str):
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class Candidate:
    row_index: int
    candidate_id: str
    row_sha256: str
    human_sha256: str
    assistant_code_sha256: str
    scene_class: str
    source_task: str
    prompt: str
    prompt_transformations: tuple[PromptTransformation, ...] = ()

    def to_dict(self) -> dict:
        return {
            "row_index": self.row_index,
            "candidate_id": self.candidate_id,
            "row_sha256": self.row_sha256,
            "human_sha256": self.human_sha256,
            "assistant_code_sha256": self.assistant_code_sha256,
            "scene_class": self.scene_class,
            "source_task": self.source_task,
            "prompt": self.prompt,
            "prompt_transformations": [item.to_dict() for item in self.prompt_transformations],
        }


@dataclass(frozen=True)
class Inspection:
    candidate: Candidate | None
    reason_codes: tuple[str, ...]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_row_bytes(row: object) -> bytes:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _replace_with_audit(
    value: str,
    pattern: re.Pattern[str],
    replacement: str,
    *,
    action: str,
    reason: str,
    transformations: list[PromptTransformation],
) -> str:
    matches = list(pattern.finditer(value))
    for match in matches:
        transformations.append(
            PromptTransformation(
                action=action,
                source=match.group(0).strip(),
                result=replacement,
                reason=reason,
            )
        )
    return pattern.sub(replacement, value)


def build_prompt_with_audit(
    human_message: str,
    code: str,
) -> tuple[str, tuple[PromptTransformation, ...]]:
    request = human_message.strip()
    match = INPUT_MARKER.search(request)
    if match:
        request = request[:match.start()].rstrip()
    if context := UNVERIFIED_CONTEXT.search(request):
        raise PromptPolicyError(
            "UNVERIFIED_VISUAL_CONTEXT",
            f"visual context is not statically verified against the target: {context.group(1).strip()}",
        )

    source_request = request
    transformations: list[PromptTransformation] = []
    request = _replace_with_audit(
        request,
        AUTHORING_VERB,
        "",
        action="rewrite",
        reason="the task is video continuation rather than authoring from scratch",
        transformations=transformations,
    )
    request = _replace_with_audit(
        request,
        re.compile(r"(?i)\bManim Community Edition\b"),
        "Manim-style",
        action="rewrite",
        reason="preserve the observable animation style without naming a code runtime",
        transformations=transformations,
    )
    for pattern, replacement in (
        (re.compile(r"(?i)\ba Manim animation\b"), "an animation"),
        (re.compile(r"(?i)\ba Manim scene\b"), "a scene"),
        (re.compile(r"(?i)\bManim animation\b"), "animation"),
        (re.compile(r"(?i)\bManim scene\b"), "scene"),
    ):
        request = _replace_with_audit(
            request,
            pattern,
            replacement,
            action="rewrite",
            reason="the prompt prefix already preserves the observable Manim style",
            transformations=transformations,
        )
    request = _replace_with_audit(
        request,
        re.compile(
            r"(?i)\bUse only valid built-in Manim animations such as "
            r"Create, FadeIn, Write, and LaggedStart\.(?:\s+|$)"
        ),
        "",
        action="drop",
        reason="implementation API constraint is not observable video content",
        transformations=transformations,
    )
    request = _replace_with_audit(
        request,
        re.compile(
            r"(?i)\bDo not use fake helpers like "
            r"DropInEffect, DrawChars, or arrange_clockwise\.(?:\s+|$)"
        ),
        "",
        action="drop",
        reason="implementation API constraint is not observable video content",
        transformations=transformations,
    )
    request = _replace_with_audit(
        request,
        re.compile(r"(?i)\bOutput code only\.(?:\s+|$)"),
        "",
        action="drop",
        reason="delivery-format instruction is not observable video content",
        transformations=transformations,
    )
    request = _replace_with_audit(
        request,
        re.compile(r"(?i)\bUse staged run_time values\b"),
        "Use clearly paced stages",
        action="rewrite",
        reason="preserve visible pacing while removing the code-level timing mechanism",
        transformations=transformations,
    )
    request = _replace_with_audit(
        request,
        re.compile(r"(?i)\b(?:with|using) explicit run_time values\b"),
        "",
        action="rewrite",
        reason="the adjacent duration remains while the code-level timing mechanism is removed",
        transformations=transformations,
    )
    request = re.sub(r"[ \t]+([,.;:])", r"\1", request)
    request = re.sub(r"[ \t]{2,}", " ", request).strip()
    request = re.sub(r"\.\s*\.", ".", request)
    request = _replace_with_audit(
        request,
        re.compile(r"(?i)\ba (?=8|11|18|80|800|8000)(?=\d*-second\b)"),
        "an ",
        action="rewrite",
        reason="correct the article without changing the duration constraint",
        transformations=transformations,
    )
    if not request:
        raise PromptPolicyError("EMPTY_VISUAL_SPECIFICATION", "prompt cleaning removed the full request")
    if FORBIDDEN_PROMPT_CODE_TERMS.search(request):
        raise PromptPolicyError(
            "UNREMOVED_CODE_IMPLEMENTATION_DIRECTIVE",
            "prompt still contains a code implementation or delivery directive",
        )
    if Counter(re.findall(r"\d+(?:[.,]\d+)*", source_request)) != Counter(
        re.findall(r"\d+(?:[.,]\d+)*", request)
    ):
        raise PromptPolicyError(
            "PROMPT_NUMERIC_SEMANTIC_DRIFT",
            "prompt transformation changed a numeric constraint",
        )
    displayed = extract_rendered_text(code)
    if displayed.unresolved:
        raise ValueError("rendered text cannot be fully resolved from source code")
    # Input already shows all ordinary-language Text/MarkupText/Paragraph/Title
    # objects.  The explicit inventory therefore contains only Tex/MathTex that
    # the code actually displays in the Target phase.  Human-only wording and
    # unused constructors never become prompt requirements.
    required = list(displayed.formula_values)
    prompt = f"{PROMPT_PREFIX}\n\n{request}"
    if required:
        prompt += f"\n\n{INPUT_TEXT_PREFIX}\n" + "\n".join(
            "- " + value.replace("\n", "\n  ") for value in required
        )
    return prompt, tuple(transformations)


def build_prompt(human_message: str, code: str) -> str:
    prompt, _ = build_prompt_with_audit(human_message, code)
    return prompt


def classify_human_task(human_message: str) -> str:
    value = " ".join(human_message.lower().split())
    if "storyboard:" in value or "storyboard into manim" in value:
        return "storyboard_to_code"
    repair_markers = (
        "broken manim code",
        "broken code:",
        "error message",
        "the code renders, but",
        "the code below may render",
        "the model output below",
        "original user request:",
    )
    repair_prefixes = (
        "fix ", "repair ", "debug ", "rewrite ", "edit ",
        "improve ", "simplify ", "increase ",
        "the instruction asks ", "the prompt asked ", "the user requested ",
    )
    if value.startswith(repair_prefixes) or any(marker in value for marker in repair_markers):
        return "code_repair"
    direct_prefixes = ("create ", "make ", "generate ", "write ", "build ", "animate ")
    if value.startswith(direct_prefixes) and ("animation" in value or "scene" in value):
        return "direct_animation"
    return "other"


def extract_python(value: str) -> str | None:
    stripped = value.strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        stripped = fenced.group(1).strip()
    marker = stripped.find("from manim import")
    if marker < 0:
        return None
    return stripped[marker:].strip() + "\n"


def dotted_root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def inspect_python(code: str) -> tuple[str | None, tuple[str, ...]]:
    reasons: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, ("PYTHON_SYNTAX_ERROR",)

    scene_classes: list[str] = []
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            roots = {alias.name.split(".", 1)[0] for alias in statement.names}
            if not roots <= ALLOWED_IMPORT_ROOTS:
                reasons.add("DISALLOWED_IMPORT")
        elif isinstance(statement, ast.ImportFrom):
            root = (statement.module or "").split(".", 1)[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                reasons.add("DISALLOWED_IMPORT")
        elif isinstance(statement, ast.ClassDef):
            base_names = {
                base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else ""
                for base in statement.bases
            }
            if base_names & SCENE_BASES:
                scene_classes.append(statement.name)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            reasons.add("TOP_LEVEL_FUNCTION")
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            value = statement.value
            if value is not None and any(isinstance(node, ast.Call) for node in ast.walk(value)):
                reasons.add("TOP_LEVEL_CALL")
        else:
            reasons.add("UNSUPPORTED_TOP_LEVEL_STATEMENT")

    if len(scene_classes) != 1:
        reasons.add("SCENE_CLASS_COUNT")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_NAMES:
                    reasons.add("DANGEROUS_CALL")
                if node.func.id in EXTERNAL_ASSET_CALLS:
                    reasons.add("EXTERNAL_ASSET")
                if node.func.id in RANDOM_CALLS:
                    reasons.add("UNCONTROLLED_RANDOMNESS")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in BLOCKED_ATTRIBUTES:
                    reasons.add("DANGEROUS_CALL")
                if node.func.attr in EXTERNAL_ASSET_CALLS:
                    reasons.add("EXTERNAL_ASSET")
                if node.func.attr in RANDOM_CALLS:
                    reasons.add("UNCONTROLLED_RANDOMNESS")
                root = dotted_root(node.func)
                if root and root not in {"self", "np", "numpy", "math", "random"}:
                    # Unknown object methods are normal in Manim; container isolation
                    # remains mandatory. This branch intentionally adds no rejection.
                    pass
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            reasons.add("GLOBAL_STATE_MUTATION")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            reasons.add("DANGEROUS_DUNDER_ACCESS")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            reasons.add("DANGEROUS_DUNDER_ACCESS")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.lower()
            if any(marker in value for marker in ("http://", "https://", "file://", "\\input", "\\include")):
                reasons.add("SUSPICIOUS_STRING_LITERAL")

    return (scene_classes[0] if len(scene_classes) == 1 else None), tuple(sorted(reasons))


def inspect_row(row_index: int, row: object) -> Inspection:
    reasons: set[str] = set()
    if not isinstance(row, dict) or not isinstance(row.get("conversations"), list):
        return Inspection(None, ("INVALID_ROW_STRUCTURE",))
    messages = row["conversations"]
    if len(messages) != 3:
        return Inspection(None, ("MESSAGE_COUNT",))
    roles = [message.get("from") if isinstance(message, dict) else None for message in messages]
    if roles != ["system", "human", "gpt"]:
        return Inspection(None, ("MESSAGE_ROLE_ORDER",))
    values = [message.get("value") if isinstance(message, dict) else None for message in messages]
    if not all(isinstance(value, str) and value.strip() for value in values):
        return Inspection(None, ("EMPTY_MESSAGE",))
    system, human, assistant = values
    source_task = classify_human_task(human)
    if source_task != "direct_animation":
        return Inspection(None, (f"SOURCE_TASK_{source_task.upper()}",))
    code = extract_python(assistant)
    if code is None:
        return Inspection(None, ("NO_COMPLETE_MANIM_CODE",))
    scene_class, code_reasons = inspect_python(code)
    reasons.update(code_reasons)
    if reasons:
        return Inspection(None, tuple(sorted(reasons)))

    try:
        prompt, prompt_transformations = build_prompt_with_audit(human, code)
    except PromptPolicyError as error:
        return Inspection(None, (error.reason_code,))
    except ValueError:
        return Inspection(None, ("UNRESOLVED_RENDERED_TEXT",))
    row_hash = sha256_bytes(canonical_row_bytes(row))
    candidate = Candidate(
        row_index=row_index,
        candidate_id=f"row-{row_index:06d}-{row_hash[:12]}",
        row_sha256=row_hash,
        human_sha256=sha256_bytes(human.strip().encode("utf-8")),
        assistant_code_sha256=sha256_bytes(code.encode("utf-8")),
        scene_class=scene_class or "",
        source_task=source_task,
        prompt=prompt,
        prompt_transformations=prompt_transformations,
    )
    return Inspection(candidate, ())


def iter_jsonl(path: Path) -> Iterator[tuple[int, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                yield index, json.loads(line)
            except json.JSONDecodeError:
                yield index, None


def load_rows(path: Path) -> list[object]:
    rows = list(iter_jsonl(path))
    if not rows:
        raise ValueError("source JSONL is empty")
    expected = list(range(len(rows)))
    actual = [index for index, _ in rows]
    if actual != expected:
        raise ValueError("source JSONL contains blank lines or unstable row numbering")
    return [row for _, row in rows]


def source_census(rows: list[object]) -> tuple[list[Candidate], Counter[str]]:
    candidates: list[Candidate] = []
    exclusions: Counter[str] = Counter()
    for row_index, row in enumerate(rows):
        inspection = inspect_row(row_index, row)
        if inspection.candidate is None:
            for reason in inspection.reason_codes:
                exclusions[reason] += 1
        else:
            candidates.append(inspection.candidate)
    if len({candidate.row_index for candidate in candidates}) != len(candidates):
        raise ValueError("candidate row identities are not unique")
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("candidate IDs are not unique")
    return candidates, exclusions
