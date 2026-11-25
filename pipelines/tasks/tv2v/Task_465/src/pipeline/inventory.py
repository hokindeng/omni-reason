"""Build the immutable all-source Task 465 census from pinned JUMP indexes."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ResponseStreamingError

from .config import (
    CHANNEL_ORDER,
    EXPECTED_CANDIDATES,
    EXPECTED_SOURCE_INDEXES,
    RAW_INVENTORY_SHA256,
    SOURCE_BUCKET,
    SOURCE_INDEX_PREFIX,
    canonical_sample_id,
)


S3_URI = re.compile(r"^s3://([^/]+)/(.+)$")
URL_COLUMNS = {channel: f"URL_Orig{channel}" for channel in CHANNEL_ORDER}
INDEX_READ_WORKERS = 8


@dataclass(frozen=True)
class RawChannel:
    name: str
    uri: str
    index_uri: str
    index_etag: str


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    source_id: str
    batch: str
    plate: str
    well: str
    site: int
    channels: tuple[RawChannel, ...]


def public_source_client() -> Any:
    return boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=INDEX_READ_WORKERS,
            connect_timeout=15,
            read_timeout=180,
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )


def _discover_indexes(client: Any) -> tuple[tuple[str, str, int, str], ...]:
    records: list[tuple[str, str, int, str]] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=SOURCE_BUCKET, Prefix=SOURCE_INDEX_PREFIX):
        for item in page.get("Contents", []):
            key = item["Key"]
            if not key.endswith("/load_data.csv"):
                continue
            relative = key.removeprefix(SOURCE_INDEX_PREFIX)
            parts = relative.split("/")
            if len(parts) != 3 or parts[-1] != "load_data.csv":
                raise ValueError(f"unexpected JUMP source index key: {key}")
            records.append(
                (parts[0], parts[1], int(item["Size"]), item["ETag"].strip('"'))
            )
    result = tuple(sorted(records))
    if len(result) != EXPECTED_SOURCE_INDEXES:
        raise ValueError(
            f"source index count changed: {len(result)}, expected {EXPECTED_SOURCE_INDEXES}"
        )
    observed_digest = hashlib.sha256(
        json.dumps(
            {"expected_candidates": EXPECTED_CANDIDATES, "source_indexes": result},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if observed_digest != RAW_INVENTORY_SHA256:
        raise ValueError("complete JUMP source-index inventory identity changed")
    return result


def _read_index(client: Any, *, key: str, size: int, etag: str) -> bytes:
    last_error: Exception | None = None
    for _ in range(5):
        response = client.get_object(Bucket=SOURCE_BUCKET, Key=key)
        body = response["Body"]
        try:
            payload = body.read()
        except (BotoCoreError, ResponseStreamingError, TimeoutError) as exc:
            last_error = exc
            continue
        finally:
            body.close()
        observed_etag = response["ETag"].strip('"')
        if len(payload) != size or observed_etag != etag:
            raise ValueError(f"pinned JUMP index identity changed: s3://{SOURCE_BUCKET}/{key}")
        if hashlib.md5(payload).hexdigest() != etag:  # noqa: S324 - pinned S3 ETag
            raise ValueError(f"pinned JUMP index content changed: s3://{SOURCE_BUCKET}/{key}")
        return payload
    raise RuntimeError(f"could not read complete JUMP index after retries: {key}") from last_error


def _row_sort_key(row: dict[str, str]) -> tuple[str, int, int]:
    well = row["Metadata_Well"]
    return well[0], int(well[1:]), int(row["Metadata_Site"])


def load_candidates(
    client: Any | None = None,
    *,
    selected_indices: set[int] | None = None,
    shard_index: int | None = None,
    num_shards: int | None = None,
) -> tuple[dict[str, Any], list[Candidate]]:
    """Validate the complete census and retain only the requested deterministic slice."""

    if (shard_index is None) != (num_shards is None):
        raise ValueError("shard_index and num_shards must be supplied together")
    if num_shards is not None and (
        num_shards <= 0 or shard_index is None or not 0 <= shard_index < num_shards
    ):
        raise ValueError("invalid shard selection")
    if selected_indices is not None and (shard_index is not None or num_shards is not None):
        raise ValueError("explicit indices and shard selection are mutually exclusive")
    if selected_indices is not None and any(
        index < 0 or index >= EXPECTED_CANDIDATES for index in selected_indices
    ):
        raise ValueError("selected candidate index is outside the frozen census")

    client = client or public_source_client()
    source_indexes = _discover_indexes(client)
    candidates: list[Candidate] = []
    index_records: list[dict[str, object]] = []
    seen_sources: set[str] = set()
    ordinal = 0

    with ThreadPoolExecutor(max_workers=INDEX_READ_WORKERS) as executor:
        for chunk_start in range(0, len(source_indexes), INDEX_READ_WORKERS):
            chunk = source_indexes[chunk_start : chunk_start + INDEX_READ_WORKERS]
            futures = {
                (batch, plate): executor.submit(
                    _read_index,
                    client,
                    key=f"{SOURCE_INDEX_PREFIX}{batch}/{plate}/load_data.csv",
                    size=size,
                    etag=etag,
                )
                for batch, plate, size, etag in chunk
            }
            for batch, plate, size, etag in chunk:
                key = f"{SOURCE_INDEX_PREFIX}{batch}/{plate}/load_data.csv"
                payload = futures[(batch, plate)].result()
                rows = sorted(
                    csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))),
                    key=_row_sort_key,
                )
                if not rows:
                    raise ValueError(f"empty pinned JUMP index: {batch}/{plate}")
                for row in rows:
                    well = row["Metadata_Well"]
                    site = int(row["Metadata_Site"])
                    uris = tuple(row[URL_COLUMNS[channel]] for channel in CHANNEL_ORDER)
                    if any(S3_URI.fullmatch(uri.rstrip("/")) is None for uri in uris):
                        raise ValueError(f"invalid channel URI in {batch}/{plate}/{well}/site-{site}")
                    if len(set(uris)) != len(CHANNEL_ORDER):
                        raise ValueError(f"duplicate channel URI in {batch}/{plate}/{well}/site-{site}")
                    source_id = f"source_4/{batch}/{plate}/{well}/site-{site}"
                    if source_id in seen_sources:
                        raise ValueError(f"duplicate source field: {source_id}")
                    seen_sources.add(source_id)
                    retain = (
                        ordinal in selected_indices
                        if selected_indices is not None
                        else shard_index is None or ordinal % num_shards == shard_index
                    )
                    if retain:
                        index_uri = f"s3://{SOURCE_BUCKET}/{key}"
                        candidates.append(
                            Candidate(
                                ordinal=ordinal,
                                sample_id=canonical_sample_id(ordinal),
                                source_id=source_id,
                                batch=batch,
                                plate=plate,
                                well=well,
                                site=site,
                                channels=tuple(
                                    RawChannel(
                                        name=channel,
                                        uri=uri,
                                        index_uri=index_uri,
                                        index_etag=etag,
                                    )
                                    for channel, uri in zip(CHANNEL_ORDER, uris, strict=True)
                                ),
                            )
                        )
                    ordinal += 1
                index_records.append(
                    {
                        "uri": f"s3://{SOURCE_BUCKET}/{key}",
                        "bytes": size,
                        "etag": etag,
                        "rows": len(rows),
                    }
                )

    if ordinal != EXPECTED_CANDIDATES:
        raise ValueError(
            f"frozen source indexes yielded {ordinal:,}, expected {EXPECTED_CANDIDATES:,}"
        )
    if selected_indices is not None and {item.ordinal for item in candidates} != selected_indices:
        raise ValueError("one or more selected candidate indices were not retained")
    expected_selected = (
        len(selected_indices)
        if selected_indices is not None
        else (
            EXPECTED_CANDIDATES
            if num_shards is None
            else (EXPECTED_CANDIDATES + num_shards - 1 - shard_index) // num_shards
        )
    )
    if len(candidates) != expected_selected:
        raise ValueError(
            f"selected census yielded {len(candidates):,}, expected {expected_selected:,}"
        )

    manifest = {
        "schema": "task465-source-native-census/3",
        "inventory_sha256": RAW_INVENTORY_SHA256,
        "counts": {
            "candidates": ordinal,
            "channels": ordinal * len(CHANNEL_ORDER),
            "batches": len({record[0] for record in source_indexes}),
            "plates": len(source_indexes),
            "indexes": len(source_indexes),
            "selected_candidates": len(candidates),
        },
        "indexes": index_records,
        "selection": (
            "all source indexes sorted by upstream S3 key; fields sorted by well row, "
            "numeric column, then site; no valid field filtered or renumbered"
        ),
        "shard": (
            None
            if num_shards is None
            else {"index": shard_index, "count": num_shards, "rule": "ordinal modulo count"}
        ),
    }
    return manifest, candidates
