#!/usr/bin/env python3
"""Read-only structural census for the pinned MimicGen PickPlace HDF5."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEMO_RE = re.compile(r"^demo_(\d+)$")
KEY_PATHS = (
    "states",
    "actions",
    "obs/agentview_image",
    "obs/robot0_eye_in_hand_image",
    "datagen_info/eef_pose",
    "datagen_info/target_pose",
    "datagen_info/gripper_action",
    "src_demo_inds",
    "src_demo_labels",
)


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def demo_sort_key(name: str) -> tuple[int, str]:
    match = DEMO_RE.fullmatch(name)
    return (int(match.group(1)), name) if match else (10**18, name)


def dataset_record(dataset: h5py.Dataset) -> dict[str, Any]:
    return {
        "shape": list(dataset.shape),
        "dtype": str(dataset.dtype),
        "chunks": list(dataset.chunks) if dataset.chunks else None,
        "compression": dataset.compression,
        "compression_opts": jsonable(dataset.compression_opts),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--source-id")
    args = parser.parse_args()

    if not args.hdf5.is_file():
        raise SystemExit("HDF5 path is not a regular file")
    observed_bytes = args.hdf5.stat().st_size
    if observed_bytes != args.expected_bytes:
        raise SystemExit("HDF5 byte count differs from pinned identity")
    observed_sha256 = digest_file(args.hdf5)
    if observed_sha256 != args.expected_sha256:
        raise SystemExit("HDF5 SHA-256 differs from pinned identity")

    with h5py.File(args.hdf5, "r", swmr=True) as handle:
        root_keys = sorted(handle.keys())
        if "data" not in handle or not isinstance(handle["data"], h5py.Group):
            raise SystemExit("HDF5 does not contain the expected data group")
        data = handle["data"]
        demo_names = sorted(
            (name for name in data.keys() if isinstance(data[name], h5py.Group)),
            key=demo_sort_key,
        )
        dataset_schemas: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "demo_count": 0,
                "dtypes": Counter(),
                "ranks": Counter(),
                "tail_shapes": Counter(),
                "first_dim_min": None,
                "first_dim_max": None,
                "length_mismatch_count": 0,
                "compression": Counter(),
                "chunks": Counter(),
            }
        )
        num_samples_values: list[int] = []
        key_presence = Counter()
        missing_by_key: dict[str, list[str]] = {key: [] for key in KEY_PATHS}
        model_file_present = 0
        per_demo_anomalies: list[dict[str, Any]] = []

        for demo_name in demo_names:
            demo = data[demo_name]
            raw_num_samples = demo.attrs.get("num_samples")
            num_samples = int(raw_num_samples) if raw_num_samples is not None else None
            if num_samples is not None:
                num_samples_values.append(num_samples)
            if "model_file" in demo.attrs:
                model_file_present += 1
            anomalies: list[str] = []
            for key in KEY_PATHS:
                if key in demo:
                    key_presence[key] += 1
                    node = demo[key]
                    if (
                        isinstance(node, h5py.Dataset)
                        and node.shape
                        and num_samples is not None
                        and int(node.shape[0]) != num_samples
                    ):
                        anomalies.append(
                            f"{key}: first_dim={node.shape[0]} num_samples={num_samples}"
                        )
                else:
                    missing_by_key[key].append(demo_name)

            def visitor(name: str, node: h5py.Group | h5py.Dataset) -> None:
                if not isinstance(node, h5py.Dataset):
                    return
                schema = dataset_schemas[name]
                schema["demo_count"] += 1
                schema["dtypes"][str(node.dtype)] += 1
                schema["ranks"][str(len(node.shape))] += 1
                tail_shape = tuple(int(item) for item in node.shape[1:]) if node.shape else ()
                schema["tail_shapes"][str(tail_shape)] += 1
                schema["compression"][str(node.compression)] += 1
                schema["chunks"][str(node.chunks)] += 1
                if node.shape:
                    first_dim = int(node.shape[0])
                    current_min = schema["first_dim_min"]
                    current_max = schema["first_dim_max"]
                    schema["first_dim_min"] = (
                        first_dim if current_min is None else min(current_min, first_dim)
                    )
                    schema["first_dim_max"] = (
                        first_dim if current_max is None else max(current_max, first_dim)
                    )
                    if num_samples is not None and first_dim != num_samples:
                        schema["length_mismatch_count"] += 1

            demo.visititems(visitor)
            if anomalies:
                per_demo_anomalies.append({"demo": demo_name, "anomalies": anomalies})

        normalized_schemas = {}
        for name, record in sorted(dataset_schemas.items()):
            normalized_schemas[name] = {
                **{
                    key: value
                    for key, value in record.items()
                    if key not in {"dtypes", "ranks", "tail_shapes", "compression", "chunks"}
                },
                "dtypes": dict(record["dtypes"]),
                "ranks": dict(record["ranks"]),
                "tail_shapes": dict(record["tail_shapes"]),
                "compression": dict(record["compression"]),
                "chunks": dict(record["chunks"]),
            }

        env_args_raw = data.attrs.get("env_args")
        env_args_text = jsonable(env_args_raw) if env_args_raw is not None else None
        try:
            env_args = json.loads(env_args_text) if isinstance(env_args_text, str) else None
        except json.JSONDecodeError:
            env_args = None

        example_name = demo_names[0] if demo_names else None
        example = data[example_name] if example_name else None
        example_datasets: dict[str, Any] = {}
        if example is not None:
            def example_visitor(name: str, node: h5py.Group | h5py.Dataset) -> None:
                if isinstance(node, h5py.Dataset):
                    example_datasets[name] = dataset_record(node)

            example.visititems(example_visitor)

        report = {
            "schema_version": "task314-mimicgen-hdf5-census/1",
            "file": {
                "path": args.source_id or args.hdf5.name,
                "bytes": observed_bytes,
                "sha256": observed_sha256,
            },
            "hdf5": {
                "libver": list(handle.libver),
                "root_keys": root_keys,
                "root_attrs": sorted(handle.attrs.keys()),
                "data_attrs": {
                    key: jsonable(value)
                    for key, value in sorted(data.attrs.items())
                    if key != "env_args"
                },
                "env_args": env_args,
                "env_args_raw_is_valid_json": env_args is not None,
            },
            "demos": {
                "count": len(demo_names),
                "first": demo_names[0] if demo_names else None,
                "last": demo_names[-1] if demo_names else None,
                "num_samples_sum": sum(num_samples_values),
                "num_samples_min": min(num_samples_values) if num_samples_values else None,
                "num_samples_max": max(num_samples_values) if num_samples_values else None,
                "num_samples_attr_count": len(num_samples_values),
                "model_file_attr_count": model_file_present,
            },
            "key_presence": {
                key: {
                    "present_count": key_presence[key],
                    "missing_count": len(missing_by_key[key]),
                    "missing_examples": missing_by_key[key][:10],
                }
                for key in KEY_PATHS
            },
            "dataset_schemas": normalized_schemas,
            "per_demo_key_length_anomalies": per_demo_anomalies,
            "example_demo": {
                "name": example_name,
                "attrs": {
                    "keys": sorted(example.attrs.keys()) if example is not None else [],
                    "num_samples": (
                        int(example.attrs["num_samples"])
                        if example is not None and "num_samples" in example.attrs
                        else None
                    ),
                    "model_file_present": (
                        example is not None and "model_file" in example.attrs
                    ),
                },
                "datasets": example_datasets,
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "demo_count": report["demos"]["count"],
                "num_samples_sum": report["demos"]["num_samples_sum"],
                "dataset_schema_count": len(report["dataset_schemas"]),
                "anomaly_count": len(report["per_demo_key_length_anomalies"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
