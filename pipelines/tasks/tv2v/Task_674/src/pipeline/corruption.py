"""Deterministic composite temporal corruption of a six-second source window."""

from __future__ import annotations

import random


FRAMES = 180
FPS = 30
MIN_CHUNK = FPS
MAX_CHUNK = 3 * FPS
OPERATION_TYPES = ("reverse", "swap", "reorder")


def _random_chunks(rng: random.Random, count: int) -> tuple[list[list[int]], list[list[int]]]:
    """Partition every source frame into random 1–3 second chunks."""
    remaining = FRAMES
    lengths = []
    for chunks_left in range(count, 0, -1):
        minimum = max(MIN_CHUNK, remaining - MAX_CHUNK * (chunks_left - 1))
        maximum = min(MAX_CHUNK, remaining - MIN_CHUNK * (chunks_left - 1))
        length = rng.randint(minimum, maximum)
        lengths.append(length)
        remaining -= length
    rng.shuffle(lengths)
    boundaries = []
    chunks = []
    start = 0
    for length in lengths:
        end = start + length
        boundaries.append([start, end])
        chunks.append(list(range(start, end)))
        start = end
    assert start == FRAMES
    return chunks, boundaries


def permutation(ordinal: int) -> tuple[list[int], dict]:
    rng = random.Random(674_674 + ordinal)
    chunk_count = rng.choice((3, 4, 5))
    chunks, boundaries = _random_chunks(rng, chunk_count)

    # Five chunks make the swapped pair disjoint from the reordered triple,
    # so all three effects remain distinct within one composite Input.
    if chunk_count == 5:
        types = list(OPERATION_TYPES)
    elif chunk_count == 4:
        types = list(rng.choice((("reverse", "swap"), ("reverse", "reorder"),
                                 ("swap", "reorder"))))
    else:
        types = list(rng.choice((("reverse", "swap"), ("reverse", "reorder"))))
    rng.shuffle(types)

    positions = list(range(chunk_count))
    swap_indices = sorted(rng.sample(positions, 2)) if "swap" in types else None
    reorder_indices = sorted(rng.sample(positions, 3)) if "reorder" in types else None
    if chunk_count == 5:
        assert swap_indices is not None
        reorder_indices = [index for index in positions if index not in swap_indices]
    elif chunk_count == 4 and "swap" in types and "reorder" in types:
        assert reorder_indices is not None
        outside = next(index for index in positions if index not in reorder_indices)
        swap_indices = sorted((outside, rng.choice(reorder_indices)))

    operations = []
    for kind in types:
        if kind == "reverse":
            index = rng.choice(positions)
            chunks[index] = list(reversed(chunks[index]))
            operations.append({"type": kind, "chunk_index": index})
        elif kind == "swap":
            assert swap_indices is not None
            first, second = swap_indices
            chunks[first], chunks[second] = chunks[second], chunks[first]
            operations.append({"type": kind, "chunk_indices": swap_indices})
        else:
            assert reorder_indices is not None
            new_order = rng.choice(((1, 2, 0), (2, 0, 1)))
            previous = [chunks[index] for index in reorder_indices]
            for position, source_index in zip(reorder_indices, new_order):
                chunks[position] = previous[source_index]
            operations.append({"type": kind, "chunk_indices": reorder_indices,
                               "new_order": list(new_order)})

    order = [frame for chunk in chunks for frame in chunk]
    if sorted(order) != list(range(FRAMES)) or order == list(range(FRAMES)):
        raise AssertionError("corruption must use each frame once in non-original order")
    detail = {
        "mode": "+".join(kind for kind in OPERATION_TYPES if kind in types),
        "blocks": boundaries,
        "operations": operations,
    }
    return order, detail
