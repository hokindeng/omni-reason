"""Audit complete retained PVDD source frames without producing training data."""

import subprocess
from core.base import resolve_clean_commit
from .config import sample_id

import argparse, concurrent.futures, hashlib, io, json, struct, zlib
from pathlib import Path
import numpy as np
from PIL import Image

EXPECTED = {
    "archive-members.json": "c5d7c3bf139004188a90fb8c4d3b00f1eb4f013652c06dab68c704f160962f2d",
    "candidates.json": "a618250e309f6dfaf7d4ad54cbbae85d6e26a118e34983a4c6ed4220467b7cb2",
}


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_asset(name, sha):
    p = PROVENANCE / name
    if digest(p) != sha:
        raise RuntimeError("Frozen inventory identity mismatch")
    return json.loads(p.read_text())


def read_bytes(disk, offset, length):
    if disk < 0 or offset < 0 or not 0 <= length < 30_000_000:
        raise RuntimeError("Member read exceeds bounds")
    out = []
    while length:
        if disk >= len(PARTS):
            raise RuntimeError("Archive read crosses final volume")
        p = PARTS[disk]
        if p is None:
            raise RuntimeError("Archive read requires an unretained original volume")
        size = p.stat().st_size
        if offset >= size:
            offset -= size
            disk += 1
            continue
        count = min(length, size - offset)
        with p.open("rb") as f:
            f.seek(offset)
            b = f.read(count)
        if len(b) != count:
            raise RuntimeError("Truncated archive member")
        out.append(b)
        length -= count
        disk += 1
        offset = 0
    return b"".join(out)


def read_png(name):
    e = MEMBERS[name]
    head = read_bytes(e["disk"], e["offset"], 30)
    h = struct.unpack("<4s5H3L2H", head)
    if h[0] != b"PK\x03\x04" or h[2] & 1 or h[3] != e["method"]:
        raise RuntimeError("Invalid member header")
    variable = read_bytes(e["disk"], e["offset"] + 30, h[-2] + h[-1])
    if variable[: h[-2]].decode("utf-8") != name:
        raise RuntimeError("Filename pairing mismatch")
    compressed = read_bytes(
        e["disk"], e["offset"] + 30 + h[-2] + h[-1], e["compressed"]
    )
    if e["method"] == 8:
        d = zlib.decompressobj(-15)
        raw = d.decompress(compressed, e["bytes"] + 1)
        if not d.eof or d.unconsumed_tail or d.unused_data:
            raise RuntimeError("Deflate identity mismatch")
    elif e["method"] == 0:
        raw = compressed
    else:
        raise RuntimeError("Unsupported compression")
    if len(raw) != e["bytes"] or zlib.crc32(raw) & 0xFFFFFFFF != e["crc"]:
        raise RuntimeError("CRC or size mismatch")
    return raw


def decode(name):
    raw = read_png(name)
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if im.mode != "RGB" or im.size != (1920, 1080):
            raise RuntimeError("Unexpected PNG media properties")
        pixels = im.tobytes()
        thumb = np.asarray(im.resize((64, 36), Image.Resampling.BOX), dtype=np.float32)
        gray = np.asarray(
            im.convert("L").resize((32, 18), Image.Resampling.BOX), dtype=np.float32
        )
    return (
        hashlib.sha256(pixels).hexdigest(),
        thumb,
        gray,
        hashlib.sha256(raw).hexdigest(),
    )


def audit(c):
    key = sample_id(c)
    p = ROOT / "audit" / f"{key}.json"
    # Recompute from verified bytes; never trust a stale per-candidate cache.
    result = {
        "sample_id": key,
        "source_id": c["source_id"],
        "segment_start": c["segment_start"],
        "status": "accepted",
        "num_frames": 30,
        "members": [],
    }
    try:
        hashes = {"input": [], "target": []}
        frames = []
        mse = []
        brightness = []
        detail = []
        for i, (a, b) in enumerate(zip(c["input_paths"], c["target_paths"])):
            ah, at, ag, ar = decode(a)
            bh, bt, bg, br = decode(b)
            if ah == bh:
                raise RuntimeError("Identical noisy and clean frame")
            hashes["input"].append(ah)
            hashes["target"].append(bh)
            frames.append(bg)
            mse.append(float(np.mean((at - bt) ** 2)))
            brightness.append(float(bt.mean()))
            detail.append(float(np.abs(np.diff(bg, axis=1)).mean()))
            result["members"].extend(
                [
                    {"role": "input", "name": a, "png_sha256": ar, "pixel_sha256": ah},
                    {"role": "target", "name": b, "png_sha256": br, "pixel_sha256": bh},
                ]
            )
        if len(set(hashes["target"])) < 2:
            raise RuntimeError("Entire clean segment is one repeated still")
        result.update(
            {
                "input_content_sha256": hashlib.sha256(
                    "".join(hashes["input"]).encode()
                ).hexdigest(),
                "target_content_sha256": hashlib.sha256(
                    "".join(hashes["target"]).encode()
                ).hexdigest(),
                "brightness": float(np.mean(brightness)),
                "low_frequency_pair_mse": float(np.mean(mse)),
                "detail": float(np.mean(detail)),
                "motion": float(np.abs(np.diff(np.stack(frames), axis=0)).mean()),
                "visual_signature": hashlib.sha256(
                    (np.stack(frames).astype(np.uint8) // 8).tobytes()
                ).hexdigest(),
            }
        )
    except Exception as e:
        result.update(status="excluded", reason=str(e))
    p.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "members"}), flush=True)
    return result


PART_NAMES = [f"trainingData-release.z{i:02d}" for i in range(1, 28)] + [
    "trainingData-release.zip"
]
PART_SIZES = [4698669056] * 27 + [1082582509]


def inventory_name(gate_b=False):
    return "gate-b-raw-inventory.json" if gate_b else "raw-inventory.json"


def validate_inventory(raw, gate_b=False):
    parts = sorted(raw.get("parts", []), key=lambda x: x["disk"])
    disks = [x["disk"] for x in parts]
    if gate_b:
        if raw.get("schema_version") != "task712-gate-b-raw-inventory/1" or not parts:
            raise RuntimeError("Version-bound Gate B Raw inventory required")
        if raw.get("raw_complete") is not (disks == list(range(28))):
            raise RuntimeError(
                "Gate B Raw completeness declaration differs from retained volumes"
            )
    elif raw.get("raw_complete") is not True or disks != list(range(28)):
        raise RuntimeError("Complete Raw inventory is required")
    if len(set(disks)) != len(disks):
        raise RuntimeError("Repeated original volumes")
    for part in parts:
        disk = part["disk"]
        if (
            type(disk) is not int
            or disk not in range(28)
            or part["name"] != PART_NAMES[disk]
            or part["bytes"] != PART_SIZES[disk]
        ):
            raise RuntimeError("Original volume name, disk or size differs")
        sha = part.get("sha256", "")
        if (
            part.get("version_id") in (None, "", "null")
            or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
        ):
            raise RuntimeError("Immutable Raw identity missing")
    return parts


def candidate_available(candidate):
    # Conservative header-extra allowance; actual reads still verify every header/CRC.
    for name in candidate["input_paths"] + candidate["target_paths"]:
        entry = MEMBERS[name]
        disk, offset = entry["disk"], entry["offset"]
        length = 30 + len(name.encode("utf-8")) + 65535 + entry["compressed"]
        while length:
            if (
                disk >= 28
                or offset < 0
                or offset >= PART_SIZES[disk]
                or PARTS[disk] is None
            ):
                return False
            count = min(length, PART_SIZES[disk] - offset)
            length -= count
            disk += 1
            offset = 0
    return True


def prepare(raw_directory, provenance_directory, gate_b=False):
    global PROVENANCE, PARTS, MEMBERS
    PROVENANCE = provenance_directory
    inventory = PROVENANCE / inventory_name(gate_b)
    raw = json.loads(inventory.read_text())
    parts = validate_inventory(raw, gate_b)
    PARTS = [None] * 28
    for entry in parts:
        p = raw_directory / entry["name"]
        if (
            p.is_symlink()
            or not p.is_file()
            or p.stat().st_size != entry["bytes"]
            or digest(p) != entry["sha256"]
        ):
            raise RuntimeError("Raw volume size or SHA-256 mismatch")
        PARTS[entry["disk"]] = p
    MEMBERS = {
        x["name"]: x
        for x in get_asset("archive-members.json", EXPECTED["archive-members.json"])
    }
    candidates = get_asset("candidates.json", EXPECTED["candidates.json"])
    if len(candidates) != 558:
        raise RuntimeError("Frozen candidate count mismatch")
    windows = {}
    used = set()
    for c in candidates:
        if c["frame_indices"] != list(range(1, 31)):
            raise RuntimeError("Frame indices must be exactly 1 through 30")
        for role, folder in [("input", "noisy"), ("target", "clean")]:
            expected = [
                f"{folder}/{folder}_{c['source_id']}_frame{c['segment_start']}_{i}.png"
                for i in range(1, 31)
            ]
            if c[role + "_paths"] != expected or any(
                x not in MEMBERS for x in expected
            ):
                raise RuntimeError("Pair/source/frame mapping mismatch")
            if used.intersection(expected):
                raise RuntimeError("Repeated source members")
            used.update(expected)
        windows.setdefault(c["source_id"], []).append(c["segment_start"])
    for starts in windows.values():
        ordered = sorted(starts)
        if any(b - a < 30 for a, b in zip(ordered, ordered[1:])):
            raise RuntimeError("Overlapping source windows")
    if len(used) != 33480:
        raise RuntimeError("Source member coverage mismatch")
    return candidates, digest(inventory)


def main():
    global ROOT
    parser = argparse.ArgumentParser(
        description="PVDD source-only census; does not generate or publish training samples"
    )
    parser.add_argument(
        "--gate-b",
        action="store_true",
        help="Audit only complete candidates available in a version-bound partial Raw inventory",
    )
    parser.add_argument("--raw-directory", type=Path, required=True)
    parser.add_argument("--provenance-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    repository = Path(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parent),
                "rev-parse",
                "--show-toplevel",
            ],
            text=True,
        ).strip()
    )
    producer_commit = resolve_clean_commit(repository)
    ROOT = args.output_directory
    candidates, raw_digest = prepare(
        args.raw_directory, args.provenance_directory, args.gate_b
    )
    if args.gate_b:
        candidates = [c for c in candidates if candidate_available(c)]
        if len({c["source_id"] for c in candidates}) < 8:
            raise RuntimeError(
                "Retained volumes do not contain eight complete distinct-source Gate B candidates"
            )
    # Avoid clobbering prior audit outputs, even if they have the same names.
    ROOT.mkdir(parents=True, exist_ok=False)
    (ROOT / "audit").mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(audit, candidates))
    seen = {}
    signatures = {}
    for r in results:
        if r["status"] != "accepted":
            continue
        identity = r["target_content_sha256"]
        if identity in seen:
            r.update(
                status="excluded",
                reason="Exact duplicate target sequence",
                duplicate_of=seen[identity],
            )
        else:
            seen[identity] = r["sample_id"]
        if r["status"] == "accepted":
            signatures.setdefault(r["visual_signature"], []).append(r["sample_id"])
    accepted = [r for r in results if r["status"] == "accepted"]
    flags = [v for v in signatures.values() if len(v) > 1]
    report = {
        "schema_version": "task712-source-census/1",
        "producer_commit": producer_commit,
        "source_census_code_sha256": digest(Path(__file__)),
        "candidate_count": 558,
        "accepted_count": len(accepted),
        "audited_scope": "gate-b" if args.gate_b else "full",
        "full_corpus_audited": not args.gate_b,
        "audited_candidate_count": len(results),
        "excluded_count": len(results) - len(accepted),
        "minimum_required": 8 if args.gate_b else 500,
        "capacity_pass": not args.gate_b and len(accepted) >= 500 and not flags,
        "gate_b_sample_pass": len(set(r["source_id"] for r in accepted)) >= 8
        and not flags,
        "source_ids": len(set(r["source_id"] for r in accepted)),
        "near_duplicate_signature_groups": flags,
        "results": results,
        "raw_inventory_sha256": raw_digest,
        "checks": [
            "Every retained original volume size, SHA-256 and immutable version; Full requires all 28",
            "frozen inventory and candidate hashes",
            "all paired PNG local headers, deflate EOF, CRC, byte counts and full RGB decode",
            "complete frame/source pairing and nonoverlapping windows",
            "exact target sequence deduplication",
        ],
        "limitations": [
            "Signature collisions require review before capacity PASS; signatures do not prove distinctness",
            "Source census is not semantic, privacy or media approval",
            "Native capture FPS is not retained; disclose packaging FPS",
            "No formal Validation or Final samples are generated",
        ],
    }
    (ROOT / "source-census.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}))
    if not report["gate_b_sample_pass" if args.gate_b else "capacity_pass"]:
        raise RuntimeError(
            "Gate B requires eight complete distinct-source groups; Full requires >=500; duplicate flags must be resolved"
        )


if __name__ == "__main__":
    main()
