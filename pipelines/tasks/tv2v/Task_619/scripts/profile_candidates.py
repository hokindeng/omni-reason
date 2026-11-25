#!/usr/bin/env python3
"""Profile deterministic candidate strides for Gate B risk selection."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sketchgraphs.data import flat_array
from sketchgraphs.data.sequence import EdgeOp


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import SOURCE_OBJECTS, SPLITS  # noqa: E402
from src.pipeline.render import extract_primitives  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=997)
    parser.add_argument("--limit-per-split", type=int, default=2500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    offset = 0
    profiles = []
    for split in SPLITS:
        source = SOURCE_OBJECTS[split]
        data = flat_array.load_dictionary_flat(
            np.load(args.source_root / str(source["filename"]), mmap_mode="r")
        )
        indices = list(range(0, len(data["sequences"]), args.stride))[: args.limit_per_split]
        for local_index in indices:
            sequence = data["sequences"][local_index]
            primitives = extract_primitives(sequence)
            profiles.append(
                {
                    "candidate_index": offset + local_index,
                    "split": split,
                    "local_index": local_index,
                    "primitive_count": len(primitives),
                    "primitive_type_counts": dict(sorted(Counter(p.kind for p in primitives).items())),
                    "construction_primitive_count": sum(p.construction for p in primitives),
                    "constraint_operation_count": sum(isinstance(op, EdgeOp) for op in sequence),
                }
            )
        offset += int(source["count"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"stride": args.stride, "profiles": profiles}, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"profile_count": len(profiles), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
