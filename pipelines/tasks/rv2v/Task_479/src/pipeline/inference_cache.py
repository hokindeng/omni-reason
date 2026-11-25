"""Task-scoped, create-only transfer cache and durable paid-call guard."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def cache_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reserve_attempt(ledger: Path, identity: dict, maximum: int) -> int:
    import fcntl
    if maximum < 1:
        raise ValueError("paid-call maximum must be positive")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        previous = [json.loads(line) for line in handle if line.strip()]
        if len(previous) >= maximum:
            raise ValueError("paid ART call cap reached; no additional inference allowed")
        number = len(previous) + 1
        handle.write(json.dumps({"attempt": number, "started_at": datetime.now(timezone.utc).isoformat(), "identity": identity}, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        return number


def read_transfer(root: Path, identity: dict) -> np.ndarray | None:
    key = cache_key(identity)
    png, record = root / (key + ".png"), root / (key + ".json")
    if not png.exists() and not record.exists():
        return None
    if not png.is_file() or not record.is_file():
        raise ValueError("partial transfer cache; inspect without repeating ART")
    saved = json.loads(record.read_text())
    if saved["identity"] != identity or saved["sha256"] != hashlib.sha256(png.read_bytes()).hexdigest():
        raise ValueError("transfer cache identity drift")
    image = cv2.imread(str(png))
    if image is None or image.shape != (512, 512, 3):
        raise ValueError("invalid transfer cache image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_transfer(root: Path, identity: dict, image: np.ndarray) -> str:
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("transfer geometry or dtype differs")
    root.mkdir(parents=True, exist_ok=True)
    key = cache_key(identity)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("transfer PNG encoding failed")
    payload = encoded.tobytes()
    value = hashlib.sha256(payload).hexdigest()
    with (root / (key + ".png")).open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    with (root / (key + ".json")).open("x") as handle:
        json.dump({"identity": identity, "sha256": value}, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    return value
