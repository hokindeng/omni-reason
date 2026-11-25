"""Exact-VersionId, range-read access to the shared BridgeData scripted ZIP."""

from __future__ import annotations

import binascii
import hashlib
import json
import os
import re
import struct
import tempfile
import time
import zlib
from collections import defaultdict
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError

from .config import (
    EXPECTED_BLOCKED_TRAJECTORIES, EXPECTED_ELIGIBLE_TRAJECTORIES,
    EXPECTED_IMAGES0, EXPECTED_SKILL_FAMILIES, EXPECTED_TRAJECTORIES,
    MIN_FRAMES, RAW_BUCKET, RAW_CHECKSUM_CRC32, RAW_ETAG, RAW_KEY, RAW_SIZE,
    RAW_VERSION_ID, ZIP_CENTRAL_DIRECTORY_OFFSET, ZIP_CENTRAL_DIRECTORY_SIZE,
    ZIP_CENTRAL_DIRECTORY_SHA256, ZIP_ENTRY_COUNT,
)


TRAJECTORY_FRAME = re.compile(
    r"^(scripted_raw/([^/]+)/([^/]+)/raw/(traj_group[^/]+)/(traj[^/]+))/images0/im_(\d+)\.jpg$"
)


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: str | Path, data: bytes) -> bool:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError(f"output collision: {target}")
        return False
    with target.open("xb") as handle:
        handle.write(data)
    return True


class BridgeDataArchive:
    def __init__(self, cache_root: str | Path | None = None):
        self.cache_root = Path(cache_root) if cache_root else None
        if self.cache_root:
            self.cache_root.mkdir(parents=True, exist_ok=True)
        self.client = boto3.client(
            "s3", region_name="us-east-2",
            config=BotoConfig(retries={"max_attempts": 4, "mode": "standard"}, connect_timeout=10, read_timeout=180),
        )

    def verify_head(self) -> dict:
        head = self.client.head_object(
            Bucket=RAW_BUCKET, Key=RAW_KEY, VersionId=RAW_VERSION_ID, ChecksumMode="ENABLED"
        )
        etag = head["ETag"].strip('"')
        observed = (head["ContentLength"], etag, head.get("ChecksumCRC32"), head.get("VersionId"))
        expected = (RAW_SIZE, RAW_ETAG, RAW_CHECKSUM_CRC32, RAW_VERSION_ID)
        if observed != expected:
            raise ValueError(f"shared Raw identity drift: observed={observed!r}")
        return {
            "bucket": RAW_BUCKET, "key": RAW_KEY, "version_id": RAW_VERSION_ID,
            "size": RAW_SIZE, "etag": RAW_ETAG, "checksum_crc32": RAW_CHECKSUM_CRC32,
            "server_side_encryption": head.get("ServerSideEncryption"),
        }

    def get_range(self, start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= RAW_SIZE:
            raise ValueError("invalid Raw range")
        expected = end - start + 1
        last_error = None
        for attempt in range(4):
            body = None
            try:
                body = self.client.get_object(
                    Bucket=RAW_BUCKET, Key=RAW_KEY, VersionId=RAW_VERSION_ID,
                    Range=f"bytes={start}-{end}",
                )["Body"]
                data = body.read()
                if len(data) != expected:
                    raise IOError(f"short S3 range read: expected {expected}, received {len(data)}")
                return data
            except (BotoCoreError, OSError) as exc:
                last_error = exc
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
            finally:
                if body is not None:
                    body.close()
        raise RuntimeError("unreachable S3 range retry state") from last_error

    @staticmethod
    def _zip64_values(extra: bytes, usize: int, csize: int, offset: int) -> tuple[int, int, int]:
        cursor = 0
        while cursor + 4 <= len(extra):
            field_id, field_size = struct.unpack_from("<HH", extra, cursor)
            payload = extra[cursor + 4:cursor + 4 + field_size]
            cursor += 4 + field_size
            if field_id != 0x0001:
                continue
            p = 0
            if usize == 0xFFFFFFFF:
                usize = struct.unpack_from("<Q", payload, p)[0]; p += 8
            if csize == 0xFFFFFFFF:
                csize = struct.unpack_from("<Q", payload, p)[0]; p += 8
            if offset == 0xFFFFFFFF:
                offset = struct.unpack_from("<Q", payload, p)[0]
            return usize, csize, offset
        if 0xFFFFFFFF in (usize, csize, offset):
            raise ValueError("missing ZIP64 central-directory values")
        return usize, csize, offset

    def build_index(self, index_path: str | Path) -> dict:
        index_path = Path(index_path)
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self._validate_index(index)
            self.verify_head()
            return index

        raw = self.verify_head()
        central = self.get_range(
            ZIP_CENTRAL_DIRECTORY_OFFSET,
            ZIP_CENTRAL_DIRECTORY_OFFSET + ZIP_CENTRAL_DIRECTORY_SIZE - 1,
        )
        if sha256_bytes(central) != ZIP_CENTRAL_DIRECTORY_SHA256:
            raise ValueError("frozen ZIP central-directory hash mismatch")
        groups: dict[str, list] = defaultdict(list)
        facts: dict[str, tuple[str, str, str, str]] = {}
        cursor = 0
        entries = 0
        images0 = 0
        while cursor + 46 <= len(central) and central[cursor:cursor + 4] == b"PK\x01\x02":
            entries += 1
            flags, method = struct.unpack_from("<HH", central, cursor + 8)
            crc32, csize, usize = struct.unpack_from("<LLL", central, cursor + 16)
            name_len, extra_len, comment_len = struct.unpack_from("<HHH", central, cursor + 28)
            offset = struct.unpack_from("<L", central, cursor + 42)[0]
            name_start = cursor + 46
            name_bytes = central[name_start:name_start + name_len]
            extra = central[name_start + name_len:name_start + name_len + extra_len]
            usize, csize, offset = self._zip64_values(extra, usize, csize, offset)
            name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437")
            match = TRAJECTORY_FRAME.fullmatch(name)
            if match:
                images0 += 1
                prefix, family, collection, group, trajectory, frame_number = match.groups()
                groups[prefix].append([
                    int(frame_number), name, crc32, csize, usize, method, offset,
                ])
                facts[prefix] = (family, collection, group, trajectory)
            cursor += 46 + name_len + extra_len + comment_len
        if cursor != len(central):
            raise ValueError("central-directory parse did not consume the exact frozen range")
        if entries != ZIP_ENTRY_COUNT or images0 != EXPECTED_IMAGES0:
            raise ValueError("frozen ZIP population mismatch")
        if len(groups) != EXPECTED_TRAJECTORIES:
            raise ValueError("frozen trajectory population mismatch")

        trajectories = []
        blocked = []
        for prefix in sorted(groups):
            frames = sorted(groups[prefix])
            indices = [item[0] for item in frames]
            family, collection, group, trajectory = facts[prefix]
            if len(frames) < MIN_FRAMES or indices != list(range(len(frames))):
                blocked.append({"prefix": prefix, "frame_count": len(frames), "reason": "short-or-noncontiguous-images0"})
                continue
            compact_frames = [item[1:] for item in frames]
            trajectories.append({
                "ordinal": len(trajectories), "prefix": prefix, "family": family,
                "collection": collection, "trajectory_group": group, "trajectory": trajectory,
                "frame_count": len(compact_frames), "frames": compact_frames,
                "frame_members_sha256": sha256_bytes(canonical(compact_frames)),
            })
        index = {
            "schema": "task663-source-index/1", "raw": raw,
            "central_directory_offset": ZIP_CENTRAL_DIRECTORY_OFFSET,
            "central_directory_size": ZIP_CENTRAL_DIRECTORY_SIZE,
            "central_directory_sha256": sha256_bytes(central),
            "zip_entry_count": entries, "images0_file_count": images0,
            "trajectory_count": len(groups), "eligible_count": len(trajectories),
            "blocked": blocked, "skill_family_count": len({x["family"] for x in trajectories}),
            "trajectories": trajectories,
        }
        self._validate_index(index)
        write_new(index_path, json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        return index

    @staticmethod
    def _validate_index(index: dict) -> None:
        if index.get("schema") != "task663-source-index/1":
            raise ValueError("unexpected source-index schema")
        raw = index.get("raw", {})
        if (raw.get("bucket"), raw.get("key"), raw.get("version_id"), raw.get("size"), raw.get("etag")) != (
            RAW_BUCKET, RAW_KEY, RAW_VERSION_ID, RAW_SIZE, RAW_ETAG,
        ):
            raise ValueError("source-index Raw identity drift")
        if index.get("zip_entry_count") != ZIP_ENTRY_COUNT or index.get("images0_file_count") != EXPECTED_IMAGES0:
            raise ValueError("source-index object counts drift")
        if index.get("trajectory_count") != EXPECTED_TRAJECTORIES:
            raise ValueError("source-index trajectory count drift")
        if index.get("central_directory_sha256") != ZIP_CENTRAL_DIRECTORY_SHA256:
            raise ValueError("source-index central-directory hash drift")
        if index.get("eligible_count") != EXPECTED_ELIGIBLE_TRAJECTORIES:
            raise ValueError("source-index eligible count drift")
        if len(index.get("blocked", [])) != EXPECTED_BLOCKED_TRAJECTORIES:
            raise ValueError("source-index blocked count drift")
        if index.get("skill_family_count") != EXPECTED_SKILL_FAMILIES:
            raise ValueError("source-index family count drift")
        trajectories = index.get("trajectories")
        if not isinstance(trajectories, list) or not trajectories:
            raise ValueError("source-index has no eligible trajectories")
        if [row["ordinal"] for row in trajectories] != list(range(len(trajectories))):
            raise ValueError("source-index ordinals are not canonical")

    @staticmethod
    def _verify_payloads(candidate: dict, payloads: list[bytes]) -> None:
        entries = candidate["frames"]
        if len(payloads) != len(entries):
            raise ValueError("cached/extracted frame count mismatch")
        for payload, entry in zip(payloads, entries):
            name, crc32, _csize, usize, _method, _offset = entry
            if len(payload) != usize or (binascii.crc32(payload) & 0xFFFFFFFF) != crc32:
                raise ValueError(f"frame integrity mismatch: {name}")

    def _cached_frames(self, candidate: dict) -> list[bytes] | None:
        if not self.cache_root:
            return None
        directory = self.cache_root / f"{candidate['ordinal']:09d}"
        if not directory.exists():
            return None
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("incomplete frame-cache collision")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "schema": "task663-frame-cache/1", "raw_version_id": RAW_VERSION_ID,
            "candidate_ordinal": candidate["ordinal"],
            "frame_members_sha256": candidate["frame_members_sha256"],
            "frame_count": candidate["frame_count"],
        }
        if manifest != expected:
            raise ValueError("frame-cache identity collision")
        expected_files = {"manifest.json"} | {f"frame_{i:06d}.jpg" for i in range(candidate["frame_count"])}
        if {item.name for item in directory.iterdir() if item.is_file()} != expected_files:
            raise ValueError("frame-cache file-set collision")
        payloads = [(directory / f"frame_{i:06d}.jpg").read_bytes() for i in range(candidate["frame_count"])]
        self._verify_payloads(candidate, payloads)
        return payloads

    def _store_cache(self, candidate: dict, payloads: list[bytes]) -> None:
        if not self.cache_root:
            return
        destination = self.cache_root / f"{candidate['ordinal']:09d}"
        if destination.exists():
            if self._cached_frames(candidate) != payloads:
                raise ValueError("frame-cache payload collision")
            return
        with tempfile.TemporaryDirectory(prefix=".task663-cache-", dir=self.cache_root) as temporary:
            temp = Path(temporary)
            for index, payload in enumerate(payloads):
                (temp / f"frame_{index:06d}.jpg").write_bytes(payload)
            manifest = {
                "schema": "task663-frame-cache/1", "raw_version_id": RAW_VERSION_ID,
                "candidate_ordinal": candidate["ordinal"],
                "frame_members_sha256": candidate["frame_members_sha256"],
                "frame_count": candidate["frame_count"],
            }
            (temp / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
            os.rename(temp, destination)

    def extract_frames(self, candidate: dict) -> list[bytes]:
        cached = self._cached_frames(candidate)
        if cached is not None:
            return cached
        entries = candidate["frames"]
        if not entries:
            raise ValueError("candidate has no frames")
        first = min(entries, key=lambda item: item[5])
        last = max(entries, key=lambda item: item[5])
        last_header = self.get_range(last[5], last[5] + 29)
        if last_header[:4] != b"PK\x03\x04":
            raise ValueError("invalid last local header")
        last_name_len, last_extra_len = struct.unpack_from("<HH", last_header, 26)
        span_start = first[5]
        span_end = last[5] + 30 + last_name_len + last_extra_len + last[2] - 1
        if span_end - span_start + 1 > 256 * 1024 * 1024:
            raise ValueError("trajectory archive span exceeds safety bound")
        span = self.get_range(span_start, span_end)
        decoded = []
        for name, crc32, csize, usize, method, offset in entries:
            relative = offset - span_start
            header = span[relative:relative + 30]
            if header[:4] != b"PK\x03\x04":
                raise ValueError(f"invalid local header: {name}")
            local_method = struct.unpack_from("<H", header, 8)[0]
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            data_start = relative + 30 + name_len + extra_len
            compressed = span[data_start:data_start + csize]
            if len(compressed) != csize or local_method != method:
                raise ValueError(f"compressed member mismatch: {name}")
            if method == 8:
                payload = zlib.decompress(compressed, -15)
            elif method == 0:
                payload = compressed
            else:
                raise ValueError(f"unsupported ZIP method {method}: {name}")
            if len(payload) != usize or (binascii.crc32(payload) & 0xFFFFFFFF) != crc32:
                raise ValueError(f"member integrity mismatch: {name}")
            decoded.append(payload)
        self._verify_payloads(candidate, decoded)
        self._store_cache(candidate, decoded)
        return decoded


def select_candidates(index: dict, *, pilot: bool, ordinals: list[int] | None, limit: int | None) -> list[dict]:
    trajectories = index["trajectories"]
    if ordinals:
        if len(set(ordinals)) != len(ordinals) or min(ordinals) < 0 or max(ordinals) >= len(trajectories):
            raise ValueError("candidate ordinal out of range or duplicated")
        selected = [trajectories[item] for item in ordinals]
    elif pilot:
        by_family: dict[str, list] = defaultdict(list)
        for row in trajectories:
            by_family[row["family"]].append(row)
        families = sorted(by_family)
        chosen_families = [families[round(i * (len(families) - 1) / 7)] for i in range(8)]
        selected = []
        for i, family in enumerate(chosen_families):
            rows = sorted(by_family[family], key=lambda x: (x["frame_count"], x["prefix"]))
            selected.append(rows[round(i * (len(rows) - 1) / 7)])
    else:
        selected = trajectories
    if limit is not None:
        if limit < 1:
            raise ValueError("num-samples must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("candidate selection is empty")
    return selected
