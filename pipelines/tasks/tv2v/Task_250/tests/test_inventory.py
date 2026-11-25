import hashlib
import json
from pathlib import Path

import pytest

from src.pipeline.pipeline import load_inventory


def write_inventory(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate(ordinal):
    return {"ordinal": ordinal, "input_indices": list(range(60)),
            "target_indices": list(range(60))}


def test_inventory_requires_continuous_ordinals(tmp_path):
    path = tmp_path / "inventory.jsonl"
    digest = write_inventory(path, [candidate(0), candidate(2)])
    with pytest.raises(ValueError, match="continuous"):
        load_inventory(path, digest)


def test_inventory_requires_exact_digest(tmp_path):
    path = tmp_path / "inventory.jsonl"
    write_inventory(path, [candidate(0)])
    with pytest.raises(ValueError, match="SHA-256"):
        load_inventory(path, "0" * 64)


def test_inventory_accepts_monotonic_duplicate_indices(tmp_path):
    path = tmp_path / "inventory.jsonl"
    row = candidate(0)
    row["target_indices"] = [index // 2 for index in range(60)]
    digest = write_inventory(path, [row])
    assert load_inventory(path, digest) == [row]
