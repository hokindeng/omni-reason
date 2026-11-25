"""Strict, TensorFlow-free reader for official MOVi-E TFRecord Examples."""

from __future__ import annotations

import hashlib
import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import google_crc32c
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from PIL import Image


TRAIN_PATTERN = "movi_e-train.tfrecord-*-of-01024"


@dataclass(frozen=True)
class SourceRecord:
    shard_path: Path
    shard_index: int
    record_index: int
    payload: bytes


def _example_class():
    file_proto = descriptor_pb2.FileDescriptorProto(
        name="task491_tf_example.proto", package="tensorflow", syntax="proto3"
    )
    for name, field_type in (
        ("BytesList", descriptor_pb2.FieldDescriptorProto.TYPE_BYTES),
        ("FloatList", descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("Int64List", descriptor_pb2.FieldDescriptorProto.TYPE_INT64),
    ):
        message = file_proto.message_type.add(name=name)
        field = message.field.add(
            name="value", number=1,
            label=descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED,
            type=field_type,
        )
        if field_type != descriptor_pb2.FieldDescriptorProto.TYPE_BYTES:
            field.options.packed = True
    feature = file_proto.message_type.add(name="Feature")
    feature.oneof_decl.add(name="kind")
    for number, (name, type_name) in enumerate(
        (("bytes_list", ".tensorflow.BytesList"),
         ("float_list", ".tensorflow.FloatList"),
         ("int64_list", ".tensorflow.Int64List")), 1,
    ):
        feature.field.add(
            name=name, number=number,
            label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
            type=descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
            type_name=type_name, oneof_index=0,
        )
    features = file_proto.message_type.add(name="Features")
    entry = features.nested_type.add(name="FeatureEntry")
    entry.options.map_entry = True
    entry.field.add(
        name="key", number=1,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_STRING,
    )
    entry.field.add(
        name="value", number=2,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        type_name=".tensorflow.Feature",
    )
    features.field.add(
        name="feature", number=1,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        type_name=".tensorflow.Features.FeatureEntry",
    )
    example = file_proto.message_type.add(name="Example")
    example.field.add(
        name="features", number=1,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        type_name=".tensorflow.Features",
    )
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_proto)
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName("tensorflow.Example")
    )


EXAMPLE_CLASS = _example_class()


def masked_crc32c(data: bytes) -> int:
    value = int(google_crc32c.value(data))
    return ((value >> 15) | (value << 17)) + 0xA282EAD8 & 0xFFFFFFFF


def iter_tfrecord(path: Path) -> Iterator[tuple[int, bytes]]:
    with path.open("rb") as handle:
        index = 0
        while True:
            length_bytes = handle.read(8)
            if not length_bytes:
                return
            length_crc = handle.read(4)
            if len(length_bytes) != 8 or len(length_crc) != 4:
                raise ValueError(f"truncated TFRecord header: {path}")
            if struct.unpack("<I", length_crc)[0] != masked_crc32c(length_bytes):
                raise ValueError(f"TFRecord length CRC mismatch: {path} record {index}")
            length = struct.unpack("<Q", length_bytes)[0]
            payload = handle.read(length)
            payload_crc = handle.read(4)
            if len(payload) != length or len(payload_crc) != 4:
                raise ValueError(f"truncated TFRecord payload: {path} record {index}")
            if struct.unpack("<I", payload_crc)[0] != masked_crc32c(payload):
                raise ValueError(f"TFRecord payload CRC mismatch: {path} record {index}")
            yield index, payload
            index += 1


def shard_index(path: Path) -> int:
    marker = ".tfrecord-"
    try:
        return int(path.name.split(marker, 1)[1].split("-of-", 1)[0])
    except (IndexError, ValueError) as error:
        raise ValueError(f"unexpected MOVi-E shard name: {path.name}") from error


def train_shards(raw_root: Path) -> list[Path]:
    shards = sorted(raw_root.rglob(TRAIN_PATTERN), key=shard_index)
    indexes = [shard_index(path) for path in shards]
    if len(indexes) != len(set(indexes)):
        raise ValueError("duplicate MOVi-E train shard index")
    return shards


def source_records(raw_root: Path) -> Iterator[SourceRecord]:
    shards = train_shards(raw_root)
    if not shards:
        raise ValueError(f"no official MOVi-E train shards under {raw_root}")
    for path in shards:
        index = shard_index(path)
        for record_index, payload in iter_tfrecord(path):
            yield SourceRecord(path, index, record_index, payload)


def _bytes(features, name: str) -> list[bytes]:
    if name not in features or features[name].WhichOneof("kind") != "bytes_list":
        raise ValueError(f"missing bytes feature: {name}")
    return list(features[name].bytes_list.value)


def _ints(features, name: str) -> list[int]:
    if name not in features or features[name].WhichOneof("kind") != "int64_list":
        raise ValueError(f"missing int feature: {name}")
    return list(features[name].int64_list.value)


def _png(blob: bytes, mode: str) -> np.ndarray:
    with Image.open(io.BytesIO(blob)) as image:
        image.load()
        return np.asarray(image.convert(mode))


def decode_record(record: SourceRecord) -> dict:
    example = EXAMPLE_CLASS()
    example.ParseFromString(record.payload)
    features = example.features.feature
    video = np.stack([_png(value, "RGB") for value in _bytes(features, "video")])
    segmentations = np.stack(
        [_png(value, "L") for value in _bytes(features, "segmentations")]
    )
    return {
        "video": video,
        "segmentations": segmentations,
        "height": _ints(features, "metadata/height")[0],
        "width": _ints(features, "metadata/width")[0],
        "num_frames": _ints(features, "metadata/num_frames")[0],
        "num_instances": _ints(features, "metadata/num_instances")[0],
        "video_name": _bytes(features, "metadata/video_name")[0].decode("utf-8"),
        "asset_ids": [value.decode("utf-8") for value in _bytes(features, "instances/asset_id")],
        "record_sha256": hashlib.sha256(record.payload).hexdigest(),
    }
