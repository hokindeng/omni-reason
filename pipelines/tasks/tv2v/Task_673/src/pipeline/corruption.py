"""Deterministic local frame permutations for a six-second source window."""

from __future__ import annotations

import random


FRAMES = 180
FPS = 30


def source_start(ordinal: int, source_frame_count: int) -> int:
    maximum = source_frame_count - 360
    if maximum < 0:
        raise ValueError("source is shorter than six seconds")
    return 2 * random.Random(673_000 + ordinal).randrange(maximum // 2 + 1)


def permutation(ordinal: int) -> tuple[list[int], dict]:
    order = list(range(FRAMES))
    rng = random.Random(673_673 + ordinal)
    mode = rng.choice(("reverse", "swap", "shuffle"))
    if mode == "reverse":
        length = rng.randint(FPS, 3 * FPS)
        start = rng.randint(0, FRAMES - length)
        order[start : start + length] = reversed(order[start : start + length])
        detail = {"mode": mode, "blocks": [[start, start + length]]}
    elif mode == "swap":
        length = rng.randint(FPS, 2 * FPS)
        first = rng.randint(0, FRAMES - 2 * length)
        second = rng.randint(first + length, FRAMES - length)
        order[first : first + length], order[second : second + length] = (
            order[second : second + length],
            order[first : first + length],
        )
        detail = {"mode": mode, "blocks": [[first, first + length], [second, second + length]]}
    else:
        length = FPS
        start = rng.randint(0, FRAMES - 3 * length)
        block_order = rng.choice(([1, 2, 0], [2, 0, 1], [2, 1, 0]))
        blocks = [order[start + i * length : start + (i + 1) * length] for i in range(3)]
        order[start : start + 3 * length] = [frame for index in block_order for frame in blocks[index]]
        detail = {
            "mode": mode,
            "blocks": [[start + i * length, start + (i + 1) * length] for i in range(3)],
            "block_order": block_order,
        }
    if sorted(order) != list(range(FRAMES)) or order == list(range(FRAMES)):
        raise AssertionError("corruption must be a nontrivial permutation")
    return order, detail
