"""AITW raw records with framing CRC32C and immutable source verification."""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from pathlib import Path

import google_crc32c
from tfrecord import example_pb2


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def masked_crc(data):
    value = google_crc32c.value(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def records(path, with_frame=False):
    with gzip.open(path, "rb") as stream:
        while True:
            size = stream.read(8)
            if not size:
                break
            check = stream.read(4)
            if (
                len(size) != 8
                or len(check) != 4
                or struct.unpack("<I", check)[0] != masked_crc(size)
            ):
                raise ValueError("invalid TFRecord length/CRC")
            length_crc = check
            n = struct.unpack("<Q", size)[0]
            if n > 100 * 1024**2:
                raise ValueError("record exceeds 100 MiB")
            data, check = stream.read(n), stream.read(4)
            if (
                len(data) != n
                or len(check) != 4
                or struct.unpack("<I", check)[0] != masked_crc(data)
            ):
                raise ValueError("invalid TFRecord payload/CRC")
            example = example_pb2.Example()
            example.ParseFromString(data)
            features = example.features.feature
            yield (
                (features, size + length_crc + data + check) if with_frame else features
            )


def feature_bytes(features, key):
    values = features[key].bytes_list.value
    if len(values) != 1:
        raise ValueError("missing or non-scalar bytes field: " + key)
    return values[0]


def feature_int(features, key):
    values = features[key].int64_list.value
    if len(values) != 1:
        raise ValueError("missing or non-scalar integer field: " + key)
    return int(values[0])


def load_history(source_root, row):
    episode_path = (
        Path(source_root) / "selected-episodes" / (row["episode_id"] + ".tfrecord.gz")
    )
    if episode_path.exists():
        return load_retained_episode(episode_path, row)
    needs = {}
    for item in row["history_records"]:
        needs.setdefault(item["source_shard"], {})[item["record_index"]] = item
    images = {}
    native = None
    for key, indices in needs.items():
        parts = key.split("/")
        if (
            len(parts) != 3
            or parts[0] != "android-in-the-wild"
            or any(p in ("", ".", "..") for p in parts)
        ):
            raise ValueError("invalid source key")
        path = Path(source_root) / parts[1] / parts[2]
        receipt = json.loads(path.with_name(path.name + ".receipt.json").read_text())
        if (
            receipt["source_name"] != key
            or receipt["generation"] != row["source_generation"]
        ):
            raise ValueError("source generation mismatch")
        if (
            path.stat().st_size != receipt["bytes"]
            or sha256_file(path) != receipt["sha256"]
        ):
            raise ValueError("source shard hash mismatch")
        for index, f in enumerate(records(path)):
            if index not in indices:
                continue
            item = indices[index]
            if feature_bytes(f, "episode_id").decode() != row["episode_id"]:
                raise ValueError("wrong source episode")
            if feature_bytes(f, "goal_info").decode() != row["instruction"]:
                raise ValueError("wrong source instruction")
            if feature_int(f, "step_id") != item["step_id"]:
                raise ValueError("wrong source step")
            h, w, c = [
                feature_int(f, "image/" + k) for k in ("height", "width", "channels")
            ]
            if c != 3:
                raise ValueError("source must have three RGB channels")
            raw = feature_bytes(f, "image/encoded")
            if (
                len(raw) != h * w * c
                or hashlib.sha256(raw).hexdigest() != item["image_sha256"]
            ):
                raise ValueError("source image identity mismatch")
            if native is not None and native != (w, h):
                raise ValueError("resolution changed within history")
            native = (w, h)
            if item["step_id"] == row["step_id"]:
                if feature_int(f, "results/action_type") != 4:
                    raise ValueError("target action is not DUAL_POINT")
                for source_field, row_field in [
                    ("results/yx_touch", "yx_touch"),
                    ("results/yx_lift", "yx_lift"),
                ]:
                    if list(f[source_field].float_list.value) != row[row_field]:
                        raise ValueError("ground-truth coordinate mismatch")
            images[item["step_id"]] = raw
            if index >= max(indices):
                break
    if sorted(images) != list(range(row["step_id"] + 1)):
        raise ValueError("history is incomplete or contains future screens")
    return [images[i] for i in sorted(images)], native


def load_retained_episode(path, row):
    receipt = json.loads(path.with_name(path.name + ".receipt.json").read_text())
    if receipt["episode_id"] != row["episode_id"]:
        raise ValueError("retained episode provenance mismatch")
    if receipt.get("schema") == "task486-selected-episode-cache/2":
        sources = {s["source_shard"]: s for s in receipt["sources"]}
        if (
            row["source_shard"] not in sources
            or sources[row["source_shard"]]["source_generation"]
            != row["source_generation"]
        ):
            raise ValueError("expanded episode provenance mismatch")
        if not {h["source_shard"] for h in row["history_records"]} <= set(sources):
            raise ValueError("expanded history source missing")
    elif receipt["source_generation"] != row["source_generation"]:
        raise ValueError("retained episode generation mismatch")
    if (
        path.stat().st_size != receipt["bytes"]
        or sha256_file(path) != receipt["sha256"]
    ):
        raise ValueError("retained episode bytes mismatch")
    images = {}
    native = None
    expected = {x["step_id"]: x for x in row["history_records"]}
    for f in records(path):
        step = feature_int(f, "step_id")
        if step > row["step_id"]:
            break
        if step not in expected or step in images:
            raise ValueError("duplicate or unexpected history step")
        if (
            feature_bytes(f, "episode_id").decode() != row["episode_id"]
            or feature_bytes(f, "goal_info").decode() != row["instruction"]
        ):
            raise ValueError("retained source pairing mismatch")
        h, w, c = [
            feature_int(f, "image/" + k) for k in ("height", "width", "channels")
        ]
        raw = feature_bytes(f, "image/encoded")
        if (
            c != 3
            or len(raw) != w * h * c
            or hashlib.sha256(raw).hexdigest() != expected[step]["image_sha256"]
        ):
            raise ValueError("retained screenshot identity mismatch")
        if native is not None and native != (w, h):
            raise ValueError("source geometry changed")
        native = (w, h)
        if step == row["step_id"]:
            if feature_int(f, "results/action_type") != 4:
                raise ValueError("retained target is not a gesture")
            if (
                list(f["results/yx_touch"].float_list.value) != row["yx_touch"]
                or list(f["results/yx_lift"].float_list.value) != row["yx_lift"]
            ):
                raise ValueError("retained GT coordinate mismatch")
        images[step] = raw
    if sorted(images) != list(range(row["step_id"] + 1)):
        raise ValueError("incomplete retained history")
    return [images[i] for i in sorted(images)], native
