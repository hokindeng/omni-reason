from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import boto3
from botocore.config import Config

from core.base import compute_sample_fingerprint, validate_metadata
from .config import CONFIG, PROMPT, RAW_PREFIX, REVISION, TASK_ID, TASK_NAME, VERSION
from .media import encode_depth, measure_depth, probe


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_source(row):
    if not re.fullmatch(r"[0-9a-f]{32}", row["sequence"]):
        raise ValueError("Invalid sequence ID")
    if not re.fullmatch(r"wsdg-[0-9a-f]{8}", row["shard"]):
        raise ValueError("Non-Wild-SDG source")
    if not isinstance(row["ordinal"], int) or isinstance(row["ordinal"], bool) or not 0 <= row["ordinal"] < 1000000000:
        raise ValueError("Invalid stable candidate ordinal")
    if not isinstance(row["num_frames"], int) or row["num_frames"] < CONFIG["min_frames"]:
        raise ValueError("Source below declared frame minimum")
    if row["split"] not in ("train", "validation", "test", "unassigned"):
        raise ValueError("Unknown source split")
    for role, ext in (("rgb", "mp4"), ("depth", "zip")):
        item = row[role]
        if item["bucket"] != "__OMNI_TV2V_BUCKET__" or not item["key"].startswith(RAW_PREFIX):
            raise ValueError("Source outside canonical Task_577 Raw")
        if not item["key"].endswith(f"/{role}/{row['sequence']}.{ext}"):
            raise ValueError("Source key does not match exact sequence ID and role")
        if not item.get("version_id") or item["version_id"] == "null":
            raise ValueError("Unversioned source")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("Invalid source hash")
        if not isinstance(item["bytes"], int) or not 0 < item["bytes"] < 2 * 1024**3:
            raise ValueError("Source member exceeds bounded per-member size")


def load_manifest(path, scope):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema_version") != "task577-source-manifest/1" or manifest.get("revision") != REVISION:
        raise ValueError("Manifest schema or source revision mismatch")
    if manifest.get("scope") != scope:
        raise ValueError("Manifest is not for this generation scope")
    rows = manifest["sources"]
    if not rows:
        raise ValueError("Empty source manifest")
    for row in rows:
        validate_source(row)
    if rows != sorted(rows, key=lambda r: r["ordinal"]):
        raise ValueError("Source manifest order is not deterministic")
    for field in ("ordinal", "sequence"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate manifest {field}")
    if scope == "full":
        if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("split_evidence_sha256", "")):
            raise ValueError("Full requires a frozen source-family and dedup audit")
        if any(r["split"] == "unassigned" or not r.get("source_family") for r in rows):
            raise ValueError("Full requires source-family assignments")
        families = {}
        for row in rows:
            family = row["source_family"]
            if family in families and families[family] != row["split"]:
                raise ValueError("Source family crosses splits")
            families[family] = row["split"]
    return manifest


def retain_source(client, item, cache):
    dest = cache / item["sha256"]
    if dest.exists():
        if dest.stat().st_size != item["bytes"] or digest_file(dest) != item["sha256"]:
            raise ValueError("Retained source cache differs; preserve for diagnosis")
        return dest
    response = client.get_object(Bucket=item["bucket"], Key=item["key"], VersionId=item["version_id"])
    body = response["Body"]
    try:
        if response.get("VersionId") != item["version_id"] or response["ContentLength"] != item["bytes"]:
            raise ValueError("S3 source version/size drift")
        with tempfile.NamedTemporaryFile(dir=cache, prefix=".download-", delete=False) as tmp:
            temp = Path(tmp.name)
            size, h = 0, hashlib.sha256()
            for block in body.iter_chunks(chunk_size=1024 * 1024):
                size += len(block)
                if size > item["bytes"]:
                    raise ValueError("Source stream exceeded declared bound")
                h.update(block)
                tmp.write(block)
        if size != item["bytes"] or h.hexdigest() != item["sha256"]:
            raise ValueError("S3 source content checksum mismatch")
        # Hard-link publication is create-only, including concurrent ingestion.
        try:
            os.link(temp, dest)
        except FileExistsError:
            if digest_file(dest) != item["sha256"]:
                raise ValueError("Concurrent source collision")
        temp.unlink()
        return dest
    finally:
        body.close()


def media_metadata(role, observed):
    return {"file": f"{role}_video.mp4", **{k: observed[k] for k in ("width", "height", "fps", "num_frames")}}


def generate_pair(row, rgb, depth, destination, commit):
    """Pure paired transform. Called formally only after clean-commit/source admission."""
    source_media = probe(rgb)
    if source_media["num_frames"] != row["num_frames"]:
        raise ValueError("RGB decode does not match publisher frame count")
    if source_media["codec"] != "h264" or source_media["pixel_format"] != "yuv420p":
        raise ValueError("Native RGB requires an explicitly reviewed encoding adaptation")
    scale = measure_depth(depth, row["num_frames"])
    if scale["width"] * source_media["height"] != scale["height"] * source_media["width"]:
        raise ValueError("Depth and RGB do not have the same full-frame aspect ratio")
    target_media = encode_depth(depth, destination / "target_video.mp4", row["num_frames"], source_media["rate"], scale)
    shutil.copyfile(rgb, destination / "input_video.mp4")
    (destination / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    sample_id = f"{TASK_ID}_{TASK_NAME}_{row['ordinal']:09d}"
    metadata = {
        "schema_version": "1.2", "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {"dataset": "Wild-SDG-1M", "split": row["split"], "sample_id": row["sequence"],
                   "uri": f"s3://{row['rgb']['bucket']}/{row['rgb']['key']}"},
        "media": {"input": media_metadata("input", source_media), "target": media_metadata("target", target_media)},
        "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
        "optional": {"shard": row["shard"], "rgb_sha256": row["rgb"]["sha256"],
                     "depth_sha256": row["depth"]["sha256"], "rgb_version_id": row["rgb"]["version_id"],
                     "depth_version_id": row["depth"]["version_id"], "depth_uri": f"s3://{row['depth']['bucket']}/{row['depth']['key']}",
                     "scale_lower": scale["lower"], "scale_upper": scale["upper"],
                     "depth_mapping": CONFIG["mapping"], "scale_clipping": "clamp_to_sequence_bounds",
                     "scale_quantiles": CONFIG["scale_quantiles"], "scale_sample_stride": CONFIG["scale_sample_stride"],
                     "minimum_valid_depth_fraction": scale["valid_fraction_min"]},
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    (destination / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return {"scale": scale, "metadata": metadata}


def audit_sample(directory, row, commit, expected_hashes=None):
    files = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    if {p.name for p in directory.iterdir()} != files or any((directory / n).stat().st_size == 0 for n in files):
        raise ValueError("Sample is not exactly four nonempty files")
    metadata = json.loads((directory / "metadata.json").read_text())
    sample_id = f"{TASK_ID}_{TASK_NAME}_{row['ordinal']:09d}"
    validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
    expected_source = {"dataset": "Wild-SDG-1M", "split": row["split"], "sample_id": row["sequence"],
                       "uri": f"s3://{row['rgb']['bucket']}/{row['rgb']['key']}"}
    if metadata["source"] != expected_source or metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("Sample source pairing drift")
    for role in ("rgb", "depth"):
        if metadata["optional"][f"{role}_sha256"] != row[role]["sha256"] or metadata["optional"][f"{role}_version_id"] != row[role]["version_id"]:
            raise ValueError("Sample source version/hash drift")
    if (directory / "prompt.txt").read_text() != PROMPT or digest_file(directory / "input_video.mp4") != row["rgb"]["sha256"]:
        raise ValueError("Prompt or native RGB identity drift")
    for role in ("input", "target"):
        observed = probe(directory / f"{role}_video.mp4")
        if media_metadata(role, observed) != metadata["media"][role]:
            raise ValueError("Media/metadata mismatch")
    if any(metadata["media"][role]["num_frames"] != row["num_frames"] for role in ("input", "target")) or metadata["media"]["input"]["fps"] != metadata["media"]["target"]["fps"]:
        raise ValueError("Paired media timing mismatch")
    hashes = {name: digest_file(directory / name) for name in sorted(files)}
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError("Retained output checksum drift")
    return hashes


def generate(manifest, output, cache, limit, commit):
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    lock_file = output / ".generation.lock"
    with lock_file.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"manifest_sha256": digest_json(manifest), "config_sha256": digest_json(CONFIG), "producing_commit": commit}
        identity_path = output / "run-identity.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("Existing run identity differs")
        else:
            identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        rows = manifest["sources"] if limit is None else manifest["sources"][:limit]
        client = None
        results = []
        receipts = output / "receipts"
        receipts.mkdir(exist_ok=True)
        for row in rows:
            sample_id = f"{TASK_ID}_{TASK_NAME}_{row['ordinal']:09d}"
            destination, receipt_path = output / sample_id, receipts / f"{sample_id}.json"
            pending_receipt = receipts / f"{sample_id}.pending.json"
            if pending_receipt.exists():
                receipt = json.loads(pending_receipt.read_text())
                staging = output / receipt["staging_name"]
                if staging.parent != output or not staging.name.startswith(f".staging-{sample_id}-"):
                    raise ValueError("Invalid interrupted staging path")
                recovered = destination if destination.exists() else staging
                audit_sample(recovered, row, commit, receipt["hashes"])
                if not destination.exists():
                    staging.rename(destination)
                pending_receipt.rename(receipt_path)
            if destination.exists():
                if not receipt_path.exists():
                    raise ValueError("Output exists without receipt; independently reconcile before resume")
                receipt = json.loads(receipt_path.read_text())
                audit_sample(destination, row, commit, receipt["hashes"])
                results.append({"sample_id": sample_id, "status": "skipped_verified"})
                continue
            if client is None:
                client = boto3.client("s3", config=Config(retries={"max_attempts": 3, "mode": "standard"}, connect_timeout=20, read_timeout=60))
            start = time.monotonic()
            rgb = retain_source(client, row["rgb"], cache)
            depth = retain_source(client, row["depth"], cache)
            # Failures leave source caches and prior completed samples untouched.
            staging = Path(tempfile.mkdtemp(prefix=f".staging-{sample_id}-", dir=output))
            generate_pair(row, rgb, depth, staging, commit)
            hashes = audit_sample(staging, row, commit)
            receipt = {"sample_id": sample_id, "source": row, "hashes": hashes, "staging_name": staging.name,
                       "elapsed_seconds": time.monotonic() - start}
            with pending_receipt.open("x") as record:
                record.write(json.dumps(receipt, indent=2) + "\n")
                record.flush()
                os.fsync(record.fileno())
            staging.rename(destination)
            pending_receipt.rename(receipt_path)
            results.append({"sample_id": sample_id, "status": "generated"})
        return {"run": identity, "candidates_selected": len(rows), "results": results}
