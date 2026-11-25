"""Validate a hash-pinned source inventory; preserve stable source order."""

import gzip
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from .config import BUCKET, INVENTORY_SHA256, KEY, VERSION_ID


def load_inventory(path):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != INVENTORY_SHA256:
        raise ValueError("source inventory hash differs from frozen contract")
    data = json.loads(gzip.decompress(payload))
    if data.get("schema_version") != "task447-source-inventory/1":
        raise ValueError("unsupported inventory schema")
    archive = data["archive"]
    if (archive["bucket"], archive["key"], archive["version_id"]) != (
        BUCKET,
        KEY,
        VERSION_ID,
    ):
        raise ValueError("source archive identity differs")
    rows = data["candidates"]
    if (
        data["candidate_count"] != 605
        or len(rows) != 605
        or [r["ordinal"] for r in rows] != list(range(194, 799))
    ):
        raise ValueError("candidate count/order differs")
    ids = []
    for row in rows:
        path = PurePosixPath(row["prompt_member"])
        sid = path.name.removesuffix("_prompt.txt")
        if (
            path.is_absolute()
            or ".." in path.parts
            or not re.fullmatch("[0-9a-f]{32}", sid)
        ):
            raise ValueError("unsafe or invalid source identity")
        ids.append(sid)
        meta = row["metadata"]
        prompts = meta["instructions"]
        if (
            len(prompts) != 1
            or not isinstance(prompts[0], str)
            or not prompts[0].startswith("VFX Editing: ")
            or len(prompts[0].strip()) <= 13
        ):
            raise ValueError("one complete VFX instruction required")
        if any(
            meta.get(k) for k in ("img_ref_path", "img_bbox_path", "img_circle_path")
        ):
            raise ValueError("separate reference conditioning is ineligible")
        stem = str(path).removesuffix("_prompt.txt")
        for role, suffix, field in [
            ("input", "src", "src_video_path"),
            ("target", "tgt", "tgt_video_path"),
        ]:
            member = row["members"][role]
            expected = f"{stem}_{suffix}_video.mp4"
            if (
                member["path"] != expected
                or meta[field] != expected
                or member["bytes"] <= 0
                or member["compress_type"] != 0
            ):
                raise ValueError("source-target pairing/member identity mismatch")
    if ids != sorted(ids) or len(set(ids)) != 605:
        raise ValueError("publisher IDs must be unique and sorted")
    return data


def select_indices(total, num_samples=None, indices=None):
    if num_samples is not None and indices is not None:
        raise ValueError("choose first-N or explicit indices, not both")
    if num_samples is not None:
        if not 1 <= num_samples <= total:
            raise ValueError("first-N outside inventory")
        return list(range(num_samples))
    if indices is None:
        return list(range(total))
    if (
        not indices
        or len(set(indices)) != len(indices)
        or min(indices) < 0
        or max(indices) >= total
    ):
        raise ValueError("indices must be unique and in range")
    return sorted(indices)
