"""Structured, fail-closed prompt contract for future-video continuation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence


PROMPT_PREFIX = "Continue the video as the person "
VAGUE_PHRASES = (
    "an object",
    "the object",
    "some object",
    "something",
    "one position to another position",
)
HAND_BY_INTERACTION_MODE = {
    "rh_main": "right hand",
    "lh_main": "left hand",
    "bh_main": "both hands",
}
IRREGULAR_PROGRESSIVE = {
    "cap": "capping",
    "cut": "cutting",
    "flip": "flipping",
    "grip": "gripping",
    "plug": "plugging",
    "put": "putting",
    "stir": "stirring",
    "swap": "swapping",
    "uncap": "uncapping",
}
SPECIAL_ACTIONS = {
    "brush_whiteboard": "wiping the whiteboard",
    "cap_the_pen": "putting the cap on the pen",
    "flip_close_tooth_paste_cap": "flipping the toothpaste cap closed",
    "flip_open_tooth_paste_cap": "flipping the toothpaste cap open",
    "pour_in_lab": "pouring between laboratory containers",
    "put_off_alcohol_lamp": "extinguishing the alcohol lamp",
    "remove_the_pen_cap": "removing the pen cap",
    "use_gamecontroller": "using the game controller",
}
FULL_PROMPT_UNSUPPORTED_PRIMITIVES = frozenset(
    {
        "place_inside",
        "place_onto",
        "spread",
        "take_outside",
        "wipe",
    }
)


@dataclass(frozen=True)
class PromptSpec:
    action: str
    primary_object: str
    tool_or_target: str
    attributes: tuple[str, ...]
    text: str

    def as_metadata(self) -> dict[str, object]:
        return {
            "action": self.action,
            "primary_object": self.primary_object,
            "tool_or_target": self.tool_or_target,
            "attributes": list(self.attributes),
            "text": self.text,
        }


def prompt_spec_from_mapping(value: Mapping[str, object]) -> PromptSpec:
    if set(value) != {
        "action", "primary_object", "tool_or_target", "attributes", "text"
    }:
        raise ValueError("prompt spec must contain the five canonical fields")
    attributes = value["attributes"]
    if (
        not isinstance(attributes, Sequence)
        or isinstance(attributes, (str, bytes))
        or not attributes
        or any(not isinstance(item, str) for item in attributes)
    ):
        raise ValueError("prompt attributes must be a non-empty string sequence")
    spec = PromptSpec(
        action=value["action"],
        primary_object=value["primary_object"],
        tool_or_target=value["tool_or_target"],
        attributes=tuple(attributes),
        text=value["text"],
    )
    validate_prompt_spec(spec)
    return spec


def validate_prompt_spec(
    spec: PromptSpec,
    *,
    expected_object_names: Sequence[str] = (),
) -> None:
    scalar_fields = {
        "action": spec.action,
        "primary_object": spec.primary_object,
        "tool_or_target": spec.tool_or_target,
        "text": spec.text,
    }
    if any(not isinstance(value, str) or not value.strip() for value in scalar_fields.values()):
        raise ValueError("prompt action, objects, and text must be non-empty strings")
    if tuple(item.strip() for item in spec.attributes) != spec.attributes:
        raise ValueError("prompt attributes must not contain edge whitespace")
    if len(set(item.casefold() for item in spec.attributes)) != len(spec.attributes):
        raise ValueError("prompt attributes must be distinct")
    if not spec.text.startswith(PROMPT_PREFIX) or not spec.text.endswith("."):
        raise ValueError("prompt must use the canonical continuation sentence")
    if "\n" in spec.text or spec.text.count(".") != 1:
        raise ValueError("prompt must be exactly one single-line sentence")

    normalized = spec.text.casefold()
    required_phrases = (
        spec.action,
        spec.primary_object,
        spec.tool_or_target,
        *spec.attributes,
        *tuple(dict.fromkeys(expected_object_names)),
    )
    missing = [phrase for phrase in required_phrases if phrase.casefold() not in normalized]
    if missing:
        raise ValueError(
            "prompt omits required action/object/tool/attribute phrase(s): "
            + ", ".join(missing)
        )
    if any(phrase in normalized for phrase in VAGUE_PHRASES):
        raise ValueError("prompt contains a forbidden vague object or trajectory phrase")
    if spec.primary_object.casefold() == spec.tool_or_target.casefold():
        raise ValueError("primary object and tool/target must be distinct")


def exact_prompt_bytes(spec: PromptSpec) -> bytes:
    validate_prompt_spec(spec)
    return (spec.text + "\n").encode("utf-8")


def _progressive_action(primitive: str) -> str:
    if primitive in SPECIAL_ACTIONS:
        return SPECIAL_ACTIONS[primitive]
    words = primitive.replace("tooth_paste", "toothpaste").split("_")
    if not words or any(not word.isalpha() for word in words):
        raise ValueError(f"unsupported OakInk primitive: {primitive!r}")
    verb = words[0]
    if verb in IRREGULAR_PROGRESSIVE:
        progressive = IRREGULAR_PROGRESSIVE[verb]
    elif verb.endswith("ie"):
        progressive = verb[:-2] + "ying"
    elif verb.endswith("e") and not verb.endswith("ee"):
        progressive = verb[:-1] + "ing"
    else:
        progressive = verb + "ing"
    return " ".join((progressive, *words[1:]))


def _pluralize(name: str) -> str:
    if name.endswith("s"):
        return name
    if name.endswith("y") and len(name) > 1 and name[-2].casefold() not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def _join_phrases(values: Sequence[str]) -> str:
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def _object_phrase(object_names: Sequence[str]) -> str:
    counts = Counter(object_names)
    phrases = []
    for name in dict.fromkeys(object_names):
        count = counts[name]
        if count == 1:
            phrases.append(f"the {name}")
        elif count == 2:
            phrases.append(f"the two {_pluralize(name)}")
        else:
            phrases.append(f"the {count} {_pluralize(name)}")
    return _join_phrases(phrases)


def program_prompt_supported(primitive: str) -> bool:
    """Return whether source facts name a concrete object and tool/target."""
    return primitive not in FULL_PROMPT_UNSUPPORTED_PRIMITIVES


def prompt_spec_for_program(
    *,
    primitive: str,
    interaction_mode: str,
    object_names: Sequence[str],
) -> PromptSpec:
    """Build the stable Full prompt family from official action facts.

    The six Gate B prompts remain manually role-curated. This fallback covers
    every other object-bearing primitive without guessing coordinates, timing,
    a completed state, or any future trajectory.
    """
    if (
        not object_names
        or any(not isinstance(name, str) or not name.strip() for name in object_names)
    ):
        raise ValueError("program prompt requires official natural object names")
    if len({name.casefold() for name in object_names}) < 2:
        raise ValueError(
            "program prompt requires a distinct concrete tool or target object"
        )
    if not program_prompt_supported(primitive):
        raise ValueError("program primitive omits a concrete tool or target")
    try:
        hand = HAND_BY_INTERACTION_MODE[interaction_mode]
    except KeyError as error:
        raise ValueError("program prompt has an unsupported interaction mode") from error
    action = _progressive_action(primitive)
    objects = _object_phrase(object_names)
    hand_clause = f"with {hand}" if hand == "both hands" else f"with the {hand}"
    text = (
        f"{PROMPT_PREFIX}continues {action} {hand_clause}, "
        f"involving {objects}."
    )
    spec = PromptSpec(
        action=action,
        primary_object=object_names[0],
        tool_or_target=(
            next(
                (
                    name
                    for name in reversed(object_names)
                    if name.casefold() != object_names[0].casefold()
                ),
                hand,
            )
        ),
        attributes=tuple(dict.fromkeys((hand, *object_names))),
        text=text,
    )
    validate_prompt_spec(spec, expected_object_names=object_names)
    return spec
