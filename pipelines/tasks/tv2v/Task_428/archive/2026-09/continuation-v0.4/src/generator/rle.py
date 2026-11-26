"""Deterministic Procgen action programs and lossless human-readable RLE."""

from __future__ import annotations

from . import config


class _SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & ((1 << 64) - 1)

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        return z ^ (z >> 31)


def _action_pool(game: str) -> tuple[int, ...]:
    if game == "fruitbot":
        return (4,)
    movement = (1, 3, 4, 5, 7)
    if game in {"bossfight", "caveflyer", "dodgeball", "ninja", "plunder", "starpilot"}:
        return movement + (9,)
    return movement


def action_program(seed: int, length: int, game: str) -> tuple[int, ...]:
    if length <= 0 or game not in config.GAMES:
        raise ValueError("action program requires a positive length and canonical game")
    rng = _SplitMix64(seed)
    pool = _action_pool(game)
    result: list[int] = []
    previous = -1
    while len(result) < length:
        action = pool[rng.next() % len(pool)]
        if action == previous and len(pool) > 1:
            action = pool[(pool.index(action) + 1 + rng.next() % (len(pool) - 1)) % len(pool)]
        run = 1 + rng.next() % 6
        result.extend([action] * min(run, length - len(result)))
        previous = action
    return tuple(result)


def encode(actions: tuple[int, ...] | list[int]) -> str:
    if not actions:
        raise ValueError("cannot encode an empty action sequence")
    tokens: list[str] = []
    start = 0
    for index in range(1, len(actions) + 1):
        if index == len(actions) or actions[index] != actions[start]:
            action = actions[start]
            if not 0 <= action < len(config.ACTION_NAMES):
                raise ValueError(f"invalid Procgen action: {action}")
            tokens.append(f"{config.ACTION_NAMES[action]}*{index - start}")
            start = index
    return ", ".join(tokens)


def decode(text: str, *, expected_length: int | None = None) -> tuple[int, ...]:
    reverse = {name: index for index, name in enumerate(config.ACTION_NAMES)}
    result: list[int] = []
    for raw in text.split(","):
        token = raw.strip()
        if token.count("*") != 1:
            raise ValueError(f"invalid RLE token: {token}")
        name, count_text = token.split("*", 1)
        if name not in reverse or not count_text.isdigit() or int(count_text) <= 0:
            raise ValueError(f"invalid RLE token: {token}")
        result.extend([reverse[name]] * int(count_text))
    if expected_length is not None and len(result) != expected_length:
        raise ValueError(f"RLE expands to {len(result)} actions, expected {expected_length}")
    return tuple(result)
