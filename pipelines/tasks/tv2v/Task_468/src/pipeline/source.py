"""Strict local ZIP census, source member binding and deterministic window selection."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import zipfile

from PIL import Image
from .config import ARCHIVES, FRAMES_PER_SEQUENCE, SEQUENCE_COUNTS, SIDECAR, SPLITS, sample_id
from .rendering import WINDOW_FRAMES, WINDOW_STRIDE_NUMERATOR, WINDOW_STRIDE_DENOMINATOR, contract_digest, frame_facts


WINDOW_STARTS = tuple(i * WINDOW_STRIDE_NUMERATOR // WINDOW_STRIDE_DENOMINATOR
                      for i in range((FRAMES_PER_SEQUENCE - WINDOW_FRAMES) * WINDOW_STRIDE_DENOMINATOR // WINDOW_STRIDE_NUMERATOR + 1))
POTENTIAL_WINDOWS = sum(SEQUENCE_COUNTS.values()) * len(WINDOW_STARTS)


class SourceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise SourceError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def decode_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON member")
            result[key] = value
        return result
    def bad_constant(value):
        raise SourceError("nonfinite JSON constant: " + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)


def hash_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


@contextmanager
def verified_archive(path, expected_size, expected_sha):
    """Hash and read the same regular no-follow file descriptor; reject drift."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_size == expected_size, "archive size/type mismatch")
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
        require(h.hexdigest() == expected_sha, "archive SHA-256 mismatch")
        handle.seek(0)
        with zipfile.ZipFile(handle) as archive:
            yield archive
        after = os.fstat(handle.fileno())
        current = os.stat(path, follow_symlinks=False)
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        require(identity(before) == identity(after) == identity(current), "archive changed during read")


def archive_index(archive):
    entries = archive.infolist()
    require(len({e.filename for e in entries}) == len(entries), "duplicate ZIP member")
    index = {}
    for entry in entries:
        name = entry.filename
        require(not name.startswith("/") and "\\" not in name and
                all(p not in ("", ".", "..") for p in name.rstrip("/").split("/")), "unsafe ZIP path")
        require(not stat.S_ISLNK(entry.external_attr >> 16) and not entry.flag_bits & 1,
                "symlink or encrypted ZIP member")
        if not entry.is_dir():
            require(name == "sequences_info.json" or re.fullmatch(
                r"SNGS-[0-9]{3}/(Labels-GameState\.json|(img1/)?[0-9]{6}\.jpg)", name),
                "unexpected official archive member")
            require(entry.file_size > 0, "empty source member")
            index[name] = entry
    return index


def label_tables(payload, expected_frames=FRAMES_PER_SEQUENCE):
    images = payload.get("images")
    require(isinstance(images, list) and len(images) == expected_frames, "wrong image census")
    table, identities = {}, {}
    for row in images:
        require(isinstance(row, dict), "invalid image row")
        identity = row.get("image_id")
        require(type(identity) in (str, int) and str(identity).isdigit(), "invalid image_id")
        identity = str(identity)
        name = row.get("file_name")
        match = re.fullmatch(r"(?:img1/)?([0-9]{6})\.jpg", name) if isinstance(name, str) else None
        require(match is not None, "noncanonical image filename")
        frame = int(match.group(1)) - 1
        require(frame not in table and identity not in identities, "duplicate frame/image_id")
        require(row.get("width") == 1920 and row.get("height") == 1080, "wrong image geometry")
        require(row.get("is_labeled") is True and row.get("has_labeled_pitch") is True,
                "missing image/pitch label flag")
        table[frame], identities[identity] = name, frame
    require(set(table) == set(range(expected_frames)), "frame gaps or invalid origin")
    annotations = payload.get("annotations")
    require(isinstance(annotations, list), "missing annotations")
    pitches = {}
    for row in annotations:
        require(isinstance(row, dict), "invalid annotation row")
        if row.get("supercategory") != "pitch":
            continue
        key = str(row.get("image_id"))
        require(key in identities, "pitch references unknown image")
        frame = identities[key]
        require(frame not in pitches and isinstance(row.get("lines"), dict), "duplicate/missing pitch")
        pitches[frame] = row["lines"]
    require(set(pitches) == set(table), "incomplete pitch annotations")
    return table, pitches


def jpeg_member(index, sequence, filename):
    require(re.fullmatch(r"SNGS-[0-9]{3}", sequence) is not None, "invalid sequence")
    require(re.fullmatch(r"(img1/)?[0-9]{6}\.jpg", filename) is not None, "invalid image path")
    names = {f"{sequence}/{filename}"}
    if "/" not in filename:
        names.add(f"{sequence}/img1/{filename}")
    matches = names & index.keys()
    require(len(matches) == 1, "missing or ambiguous JPEG")
    return matches.pop()


def decode_jpeg(raw):
    with Image.open(io.BytesIO(raw)) as source:
        require(source.format == "JPEG" and source.size == (1920, 1080), "invalid JPEG format/geometry")
        source.load()
        return source.convert("RGB")


def sequence_candidates(split, sequence, label_sha, pitches, first_ordinal):
    facts = {f: frame_facts(pitches[f]) for f in range(FRAMES_PER_SEQUENCE)}
    accepted, excluded = [], []
    for position, start in enumerate(WINDOW_STARTS):
        frames = range(start, start + WINDOW_FRAMES)
        bad = [f for f in frames if not facts[f]["eligible"]]
        ordinal = first_ordinal + position
        row = {"ordinal": ordinal, "sample_id": sample_id(ordinal), "split": split,
               "sequence": sequence, "start_frame": start, "num_frames": WINDOW_FRAMES,
               "label_sha256": label_sha}
        if bad:
            excluded.append({**row, "reason": "fewer_than_three_visible_named_lines", "failing_frames": bad})
        else:
            accepted.append({**row, "minimum_visible_named_lines": min(facts[f]["visible_named_lines"] for f in frames),
                             "outside_point_count": sum(facts[f]["outside_points"] for f in frames)})
    return accepted, excluded


def validate_inventory(value):
    require(value.get("schema") == "task468-local-source-inventory/1", "invalid local inventory schema")
    require(value.get("render_contract_sha256") == contract_digest(), "render contract drift")
    require(value.get("formal_raw_binding") is False, "local inventory must not claim a Raw binding")
    candidates, exclusions = value["candidates"], value["exclusions"]
    combined = sorted(candidates + exclusions, key=lambda r: r["ordinal"])
    require([r["ordinal"] for r in combined] == list(range(POTENTIAL_WINDOWS)), "incomplete original-ordinal census")
    expected = sorted(combined, key=lambda r: (SPLITS.index(r["split"]), int(r["sequence"][5:]), r["start_frame"]))
    require(combined == expected, "source order drift")
    require(candidates == sorted(candidates, key=lambda r: r["ordinal"]), "candidate order drift")
    require(len({r["sample_id"] for r in combined}) == POTENTIAL_WINDOWS, "duplicate sample identities")
    for row in combined:
        require(row["sample_id"] == sample_id(row["ordinal"]) and row["num_frames"] == WINDOW_FRAMES and
                row["start_frame"] in WINDOW_STARTS, "invalid candidate identity/window")
        require(isinstance(row["sequence"], str) and re.fullmatch(r"SNGS-[0-9]{3}", row["sequence"]) and
                isinstance(row["label_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", row["label_sha256"]),
                "invalid sequence/label identity")
    for split in SPLITS:
        groups = {}
        for row in combined:
            if row["split"] == split:
                groups.setdefault(row["sequence"], []).append(row)
        require(len(groups) == SEQUENCE_COUNTS[split], "per-split sequence census drift")
        for rows in groups.values():
            require([row["start_frame"] for row in rows] == list(WINDOW_STARTS) and
                    len({row["label_sha256"] for row in rows}) == 1, "duplicate/missing window or label drift")
    require({s: sum(r["split"] == s for r in candidates) for s in SPLITS} == value["counts_by_split"],
            "candidate count mismatch")
    require(len(candidates) == value["candidate_count"], "candidate count drift")


def select_candidates(inventory, *, count=None, ids=None):
    validate_inventory(inventory)
    require(not (count is not None and ids is not None), "count and explicit IDs are exclusive")
    rows = inventory["candidates"]
    if ids is not None:
        require(isinstance(ids, list) and ids and all(isinstance(s, str) for s in ids) and
                len(set(ids)) == len(ids), "invalid duplicate/empty selection")
        by_id = {r["sample_id"]: r for r in rows}
        require(set(ids) <= by_id.keys(), "unknown or excluded sample ID")
        chosen = [by_id[s] for s in ids]
        require(chosen == sorted(chosen, key=lambda r: r["ordinal"]), "explicit IDs must be in canonical order")
        return chosen
    require(count is None or (type(count) is int and 0 <= count <= len(rows)), "invalid first-N count")
    return rows if count is None else rows[:count]


def build_inventory(archive_root, *, full_jpeg_decode=False, progress=None):
    archive_root = Path(archive_root).resolve(strict=True)
    candidates, exclusions, sequences, archives = [], [], [], []
    ordinal = 0
    for split in SPLITS:
        size, archive_sha = ARCHIVES[split]
        with verified_archive(archive_root / f"{split}.zip", size, archive_sha) as archive:
            index = archive_index(archive)
            sidecar = archive.read("sequences_info.json")
            require((len(sidecar), hashlib.sha256(sidecar).hexdigest()) == SIDECAR, "sidecar identity mismatch")
            labels = sorted((n for n in index if n.endswith("/Labels-GameState.json")),
                            key=lambda n: int(n.split("/")[0][5:]))
            require(len(labels) == SEQUENCE_COUNTS[split], "official sequence census changed")
            require(sum(n.endswith(".jpg") for n in index) == len(labels) * FRAMES_PER_SEQUENCE,
                    "JPEG member census mismatch")
            consumed = {"sequences_info.json"}
            for member in labels:
                raw = archive.read(member)
                label_sha = hashlib.sha256(raw).hexdigest()
                table, pitches = label_tables(decode_json(raw))
                sequence = member.split("/")[0]
                accepted, rejected = sequence_candidates(split, sequence, label_sha, pitches, ordinal)
                ordinal += len(WINDOW_STARTS)
                candidates.extend(accepted)
                exclusions.extend(rejected)
                frames = []
                for frame in range(FRAMES_PER_SEQUENCE):
                    name = jpeg_member(index, sequence, table[frame])
                    consumed.add(name)
                    content = archive.read(name)  # Complete read verifies CRC even without decode.
                    if full_jpeg_decode:
                        with decode_jpeg(content):
                            pass
                    frames.append({"frame": frame, "member": name, "bytes": len(content),
                                   "sha256": hashlib.sha256(content).hexdigest()})
                consumed.add(member)
                sequences.append({"split": split, "sequence": sequence, "label_member": member,
                                  "label_sha256": label_sha, "label_bytes": len(raw),
                                  "frames": frames, "frames_sha256": digest(frames)})
                if progress:
                    progress({"phase": "source-sequence", "split": split, "sequence": sequence,
                              "sequences": len(sequences), "candidates": len(candidates),
                              "jpeg_decode": full_jpeg_decode})
            require(consumed == index.keys(), "unbound extra source members")
        archives.append({"split": split, "bytes": size, "sha256": archive_sha})
    value = {"schema": "task468-local-source-inventory/1", "formal_raw_binding": False,
             "render_contract_sha256": contract_digest(), "archives": archives,
             "sequences": sequences, "source_jpeg_count": 123000, "source_label_count": 164,
             "complete_member_hashes": True, "complete_jpeg_decode": full_jpeg_decode,
             "candidate_count": len(candidates),
             "counts_by_split": {s: sum(r["split"] == s for r in candidates) for s in SPLITS},
             "candidates": candidates, "exclusions": exclusions}
    validate_inventory(value)
    return value


def save_inventory(path, value):
    validate_inventory(value)
    with Path(path).open("xb") as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def load_formal_source(manifest_path, receipt_path, authority_path):
    """Accept only fixed digests sealed in the producing task commit.

    A receipt describes an already-completed independent S3 exact-version
    readback. This function does not perform, authorize, or fabricate one.
    """
    authority = decode_json(Path(authority_path).read_bytes())
    require(authority.get("schema") == "task468-source-authority/1" and
            authority.get("status") == "SEALED", "formal source binding is UNSEALED")
    manifest_raw = Path(manifest_path).read_bytes()
    require(hashlib.sha256(manifest_raw).hexdigest() == authority.get("local_member_inventory_sha256"),
            "local inventory differs from committed source authority")
    receipt_raw = Path(receipt_path).read_bytes()
    require(hashlib.sha256(receipt_raw).hexdigest() == authority.get("raw_readback_receipt_sha256"),
            "Raw receipt differs from committed source authority")
    inventory = decode_json(manifest_raw)
    validate_inventory(inventory)
    require(inventory.get("complete_jpeg_decode") is True and inventory.get("complete_member_hashes") is True,
            "formal generation requires completed full-source JPEG and member audit")
    receipt = decode_json(receipt_raw)
    require(receipt.get("schema") == "task468-raw-readback/1" and
            receipt.get("status") == "EXACT_VERSION_FULL_READBACK_PASS", "invalid Raw readback result")
    objects = receipt.get("objects")
    require(isinstance(objects, list) and len(objects) == 3 and
            [r.get("split") for r in objects] == list(SPLITS), "Raw archive census/order mismatch")
    bindings = {}
    for row in objects:
        split = row["split"]
        require((row.get("bytes"), row.get("sha256")) == ARCHIVES[split], "Raw/source archive identity mismatch")
        uri, version = row.get("uri"), row.get("version_id")
        require(isinstance(uri, str) and uri.startswith("s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/") and
                "?" not in uri and "#" not in uri and "/../" not in uri, "invalid Raw URI")
        require(isinstance(version, str) and version not in ("", "null"), "missing Raw VersionId")
        bindings[split] = {"uri": uri, "version_id": version, "archive_sha256": row["sha256"],
                           "readback_receipt_sha256": authority["raw_readback_receipt_sha256"]}
    require(len({b["uri"] for b in bindings.values()}) == 3, "different source archives reuse the same Raw URI")
    return inventory, bindings


def load_window(archive, index, candidate, sequence_record):
    """Reconstruct each requested window from the same source archive descriptor."""
    require((sequence_record["split"], sequence_record["sequence"], sequence_record["label_sha256"]) ==
            (candidate["split"], candidate["sequence"], candidate["label_sha256"]), "window/sequence identity mismatch")
    label = archive.read(sequence_record["label_member"])
    require(hashlib.sha256(label).hexdigest() == candidate["label_sha256"], "label digest mismatch")
    table, pitches = label_tables(decode_json(label))
    frames = sequence_record["frames"]
    require(len(frames) == FRAMES_PER_SEQUENCE and digest(frames) == sequence_record["frames_sha256"],
            "sequence member inventory drift")
    start = candidate["start_frame"]
    members, content, geometry = [], [], []
    for frame in range(start, start + WINDOW_FRAMES):
        row = frames[frame]
        name = jpeg_member(index, candidate["sequence"], table[frame])
        require(row["frame"] == frame and row["member"] == name, "source member/frame misalignment")
        raw = archive.read(name)
        require(len(raw) == row["bytes"] and hashlib.sha256(raw).hexdigest() == row["sha256"],
                "JPEG member identity mismatch")
        require(frame_facts(pitches[frame])["eligible"], "source window no longer eligible")
        members.append(row)
        content.append(raw)
        geometry.append(pitches[frame])
    return content, geometry, members
