"""Deterministic removal of ReCo QA wrappers without inventing Prompt content."""

from __future__ import annotations

IMPERATIVE_PREFIXES = (
    "Add",
    "Black",
    "Brighten",
    "Change",
    "Close",
    "Convert",
    "Cover",
    "Display",
    "Extend",
    "Flatten",
    "Give",
    "Make",
    "Obscure",
    "Pull",
    "Reduce",
    "Remove",
    "Replace",
    "Shorten",
    "Smooth",
    "Soften",
    "Transform",
    "Trim",
)
_MARKUP_PREFIXES = (
    "*",
    "-",
    "[",
    "`",
    "The ",
    "Here ",
    "I ",
    "INSTRU",
    "Let's ",
    "A ",
)


def _clean_candidate(value: str) -> str | None:
    value = value.strip().strip('"').strip()
    if not value or len(value) > 500 or "\n" in value or "\r" in value:
        return None
    first = value.split(None, 1)[0]
    if first not in IMPERATIVE_PREFIXES or len(value.split()) < 3:
        return None
    return value


def normalize_prompt(value: object) -> tuple[str, str] | None:
    """Return one model-visible instruction or fail closed for unresolved prose."""

    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None

    direct = _clean_candidate(raw)
    if direct is not None and not raw.startswith(_MARKUP_PREFIXES):
        return direct, "strip-outer-whitespace"

    if raw.startswith("**** "):
        candidate = _clean_candidate(raw[5:])
        if candidate is not None:
            return candidate, "strip-leading-markdown"

    if raw.startswith("**Instruction:** ") and " **Output:**" in raw:
        field = raw[len("**Instruction:** ") :].split(" **Output:**", 1)[0]
        candidate = _clean_candidate(field)
        if candidate is not None:
            return candidate, "extract-instruction-field"

    for prefix in ("INSTRU NEW: ", "INSTRUCTION: ", "INSTRUCTION New "):
        if raw.startswith(prefix):
            candidate = _clean_candidate(raw[len(prefix) :])
            if candidate is not None:
                return candidate, "strip-instruction-wrapper"

    latest_position = -1
    latest_prompt = ""
    for verb in IMPERATIVE_PREFIXES:
        for separator in ("  ", "\n", "\r"):
            marker = f"{separator}{verb} "
            position = raw.rfind(marker)
            if position > latest_position:
                latest_position = position
                latest_prompt = raw[position + len(separator) :]
    if latest_position >= 0:
        candidate = _clean_candidate(latest_prompt)
        if candidate is not None:
            return candidate, "extract-final-imperative"
    return None
