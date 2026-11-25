"""Task orchestration. Formal generation fails closed without a clean commit and Raw receipt."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .config import (
    FPS,
    HEIGHT,
    PROMPT,
    SCREEN_FRAMES,
    TAIL_FRAMES,
    TASK_ID,
    TASK_NAME,
    VERSION,
    WIDTH,
    audit_population,
    digest,
    read_json,
    require_bounded_history,
    require_tap_target,
)
from .media import audit_decode, encode, frames, letterbox, transform_yx
from .policy import validate_generation_scope
from .source import load_history, sha256_file


def make_media(row, source_root, destination):
    require_tap_target(row)
    require_bounded_history(row)
    raw_screens, native = load_history(source_root, row)
    converted = [letterbox(raw, *native) for raw in raw_screens]
    screens = [item[0] for item in converted]
    geometry = converted[-1][1]
    if any(item[1] != geometry for item in converted):
        raise ValueError("letterbox geometry drift")
    audits = {}
    for role in ("input", "target"):
        path = destination / (role + "_video.mp4")
        encode(path, frames(screens, row, geometry, role == "target"))
        audits[role] = audit_decode(
            path, frames(screens, row, geometry, role == "target")
        )
    return geometry, audits


def metadata(row, geometry, commit, raw_uri, raw_sources=None):
    if not raw_uri.startswith("s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"):
        raise ValueError("formal source must be verified Raw")
    history_count = len(row["history_records"]) * SCREEN_FRAMES
    optional = {
        "instruction": row["instruction"],
        "subset": row["subset"],
        "episode_id": row["episode_id"],
        "step_id": row["step_id"],
        "action_type": row["mode"],
        "source_action_type": 4,
        "normalized_touch_yx": row["yx_touch"],
        "normalized_lift_yx": row["yx_lift"],
        "touch_xy": list(transform_yx(row["yx_touch"], geometry)),
        "lift_xy": list(transform_yx(row["yx_lift"], geometry)),
        "letterbox": geometry,
        "image_origin": "AITW ordered raw-RGB screenshots",
        "history": row["history_records"],
        "source_generation": row["source_generation"],
        "instruction_template": row["instruction_template"],
        "split_group": row["split_group"],
        "screen_hold_frames": SCREEN_FRAMES,
        "tail_frames": TAIL_FRAMES,
        "coordinate_space": "normalized yx -> continuous letterboxed xy",
    }
    if raw_sources is not None:
        optional["raw_sources"] = raw_sources
    result = {
        "schema_version": "1.2",
        "sample_id": row["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "Android in the Wild (AITW)",
            "split": row["split"],
            "sample_id": row["episode_id"] + ":" + str(row["step_id"]),
            "uri": raw_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "num_frames": history_count,
            },
            "target": {
                "file": "target_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "num_frames": history_count + TAIL_FRAMES,
            },
        },
        "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    result["identity"]["sample_fingerprint"] = compute_sample_fingerprint(result)
    validate_metadata(
        result, sample_id=row["sample_id"], expected_commit=commit, require_1_2=True
    )
    return result


def verify_raw_object(row, raw_receipt, source_root, s3, cache):
    if raw_receipt.get("schema") == "task486-raw-publication/2":
        return verify_packed_raw(row, raw_receipt, source_root, s3, cache)
    expected_prefix = "raw/taxonomy/" + TASK_ID + "_" + TASK_NAME + "_data-pipeline/"
    key = expected_prefix + "selected-episodes/" + row["episode_id"] + ".tfrecord.gz"
    inventory = {item["key"]: item for item in raw_receipt["objects"]}
    if key not in inventory:
        raise ValueError("selected episode missing from Raw publication")
    item = inventory[key]
    if item.get("bucket") != "__OMNI_TV2V_BUCKET__" or not item.get("version_id"):
        raise ValueError("Raw must have exact bucket and immutable version")
    local = (
        Path(source_root) / "selected-episodes" / (row["episode_id"] + ".tfrecord.gz")
    )
    if local.stat().st_size != item["bytes"] or sha256_file(local) != item["sha256"]:
        raise ValueError("local retained Raw does not match published identity")
    if key not in cache:
        import hashlib

        response = s3.get_object(
            Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=item["version_id"]
        )
        if response.get("VersionId") != item["version_id"]:
            raise ValueError("Raw version response mismatch")
        h = hashlib.sha256()
        size = 0
        with response["Body"] as body:
            for chunk in iter(lambda: body.read(8 * 1024**2), b""):
                h.update(chunk)
                size += len(chunk)
        if size != item["bytes"] or h.hexdigest() != item["sha256"]:
            raise ValueError("Raw full readback mismatch")
        cache.add(key)
    return "s3://__OMNI_TV2V_BUCKET__/" + key


def generate(
    repository,
    manifest_path,
    source_root,
    output_root,
    raw_receipt_path,
    num_samples=None,
    selected_ids=None,
    scope="validation",
):
    import shutil

    import boto3

    repository = Path(repository).resolve()
    task_root = Path(__file__).resolve().parents[2]
    supported_roots = {repository, repository / "pipelines/tasks/tv2v/Task_486"}
    if task_root not in supported_roots:
        raise ValueError(
            "executing task code does not belong to the producing repository"
        )
    if Path(output_root).resolve().is_relative_to(repository):
        raise ValueError("generated media must remain outside the code checkout")
    commit = resolve_clean_commit(repository)
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", str(Path(__file__).resolve())],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode:
        raise ValueError("executing pipeline is not tracked by the producing commit")
    manifest = read_json(manifest_path)
    rows = manifest["rows"]
    if digest(rows) != manifest["candidate_digest"]:
        raise ValueError("candidate manifest digest mismatch")
    audit_population(
        rows,
        episode_cap=manifest.get("selection_policy", {}).get(
            "episode_cap_per_instruction", 3
        ),
    )
    configuration = json.loads(
        (task_root / "config/2026-09-08_tap-short-v5.json").read_text()
    )
    approved_sources = read_json(
        task_root / "config" / configuration["full_source_inventory_file"]
    )
    raw = json.loads(Path(raw_receipt_path).read_text())
    if (
        raw.get("schema")
        not in {"task486-raw-publication/1", "task486-raw-publication/2"}
        or raw.get("candidate_digest") != manifest["candidate_digest"]
    ):
        raise ValueError("Raw publication does not bind this population")
    if selected_ids is not None:
        selected = set(selected_ids)
        if len(selected) != len(selected_ids) or not selected <= {
            r["sample_id"] for r in rows
        }:
            raise ValueError("invalid explicit sample selection")
        rows = [r for r in rows if r["sample_id"] in selected]
    elif num_samples is not None:
        if num_samples < 1 or num_samples > len(rows):
            raise ValueError("invalid first-N")
        rows = rows[:num_samples]
    validate_generation_scope(
        manifest,
        configuration,
        approved_sources,
        scope,
        len(rows),
        selected_ids is not None or num_samples is not None,
    )
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    audits = output.parent / (output.name + "-audit")
    audits.mkdir(exist_ok=True)
    s3 = boto3.client("s3")
    verified = set()
    result = {"producing_commit": commit, "generated": 0, "skipped": 0, "samples": []}
    for row in rows:
        require_tap_target(row)
        raw_uri = verify_raw_object(row, raw, source_root, s3, verified)
        destination = output / row["sample_id"]
        original, native = load_history(source_root, row)
        converted = [letterbox(image, *native) for image in original]
        screens, geometry = [x[0] for x in converted], converted[-1][1]
        expected = metadata(row, geometry, commit, raw_uri, raw_sources_for(row, raw))
        if destination.exists():
            if {p.name for p in destination.iterdir()} != {
                "input_video.mp4",
                "target_video.mp4",
                "metadata.json",
                "prompt.txt",
            }:
                raise ValueError("existing sample has wrong payload inventory")
            if json.loads((destination / "metadata.json").read_text()) != expected:
                raise ValueError("existing sample metadata mismatch")
            if (destination / "prompt.txt").read_text() != PROMPT.format(
                instruction=row["instruction"]
            ) + "\n":
                raise ValueError("existing Prompt mismatch")
            for role in ("input", "target"):
                audit_decode(
                    destination / (role + "_video.mp4"),
                    frames(screens, row, geometry, role == "target"),
                )
            result["skipped"] += 1
        else:
            if shutil.disk_usage(output.parent).free < 512 * 1024**2:
                raise RuntimeError(
                    "insufficient space; generation stopped before next sample"
                )
            temporary = Path(
                tempfile.mkdtemp(prefix="task486-partial-", dir=output.parent)
            )
            for role in ("input", "target"):
                path = temporary / (role + "_video.mp4")
                encode(path, frames(screens, row, geometry, role == "target"))
                audit_decode(path, frames(screens, row, geometry, role == "target"))
            (temporary / "prompt.txt").write_text(
                PROMPT.format(instruction=row["instruction"]) + "\n", encoding="utf-8"
            )
            (temporary / "metadata.json").write_text(
                json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if destination.exists():
                raise FileExistsError("concurrent output collision")
            temporary.rename(destination)
            result["generated"] += 1
        inventory = [
            {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(destination.iterdir())
        ]
        record = {
            "sample_id": row["sample_id"],
            "files": inventory,
            "every_rgb_pixel_exact": True,
        }
        receipt_path = audits / (row["sample_id"] + ".json")
        encoded = json.dumps(record, sort_keys=True, indent=2) + "\n"
        if receipt_path.exists() and receipt_path.read_text() != encoded:
            raise ValueError("output identity changed on resume")
        if not receipt_path.exists():
            receipt_path.write_text(encoded)
        result["samples"].append(record)
        print(
            json.dumps(
                {
                    "sample_id": row["sample_id"],
                    "generated": result["generated"],
                    "skipped": result["skipped"],
                }
            ),
            flush=True,
        )
    return result


def raw_sources_for(row, publication):
    if publication.get("schema") != "task486-raw-publication/2":
        return None
    lookup = {
        r["source_shard"]: r for r in publication["objects"] if r.get("source_shard")
    }
    names = sorted({h["source_shard"] for h in row["history_records"]})
    if not set(names) <= set(lookup):
        raise ValueError("missing packed Raw source")
    fields = (
        "bucket",
        "key",
        "version_id",
        "bytes",
        "sha256",
        "source_shard",
        "source_generation",
        "source_sha256",
    )
    return [{key: lookup[name][key] for key in fields} for name in names]


def verify_packed_raw(row, publication, source_root, s3, cache):
    import hashlib

    if not publication.get("every_version_full_readback"):
        raise ValueError("Raw publication is not verified")
    local = (
        Path(source_root) / "selected-episodes" / (row["episode_id"] + ".tfrecord.gz")
    )
    receipt = json.loads(local.with_name(local.name + ".receipt.json").read_text())
    if (
        receipt.get("schema") != "task486-selected-episode-cache/2"
        or receipt.get("candidate_digest") != publication["candidate_digest"]
        or receipt["episode_id"] != row["episode_id"]
    ):
        raise ValueError("local episode cache binding mismatch")
    if (
        local.stat().st_size != receipt["bytes"]
        or sha256_file(local) != receipt["sha256"]
    ):
        raise ValueError("local episode cache changed")
    cached_sources = {r["source_shard"]: r for r in receipt["sources"]}
    sources = raw_sources_for(row, publication)
    prefix = "raw/taxonomy/" + TASK_ID + "_" + TASK_NAME + "_data-pipeline/intakes/"
    for item in sources:
        if (
            item["bucket"] != "__OMNI_TV2V_BUCKET__"
            or not item["key"].startswith(prefix)
            or not item["version_id"]
        ):
            raise ValueError("unexpected packed Raw identity")
        actual = cached_sources.get(item["source_shard"], {})
        if any(actual.get(key) != value for key, value in item.items()):
            raise ValueError("cache source versions differ from published Raw")
        identity = (item["key"], item["version_id"])
        if identity in cache:
            continue
        response = s3.get_object(
            Bucket=item["bucket"], Key=item["key"], VersionId=item["version_id"]
        )
        h, count = hashlib.sha256(), 0
        with response["Body"] as body:
            for chunk in iter(lambda: body.read(8 * 1024**2), b""):
                h.update(chunk)
                count += len(chunk)
        if (
            response.get("VersionId") != item["version_id"]
            or count != item["bytes"]
            or h.hexdigest() != item["sha256"]
        ):
            raise ValueError("packed Raw full version readback mismatch")
        cache.add(identity)
    return "s3://__OMNI_TV2V_BUCKET__/" + sources[0]["key"]
