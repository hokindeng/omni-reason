#!/usr/bin/env python3
"""Audit all four version-bound ReCo configs without reading video payloads."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import boto3
from botocore.config import Config


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET,
    FAMILIES,
    FAMILY_BY_NAME,
    REGION,
    SOURCE_REVISION,
)
from src.pipeline.pair_policy import valid_pair  # noqa: E402
from src.pipeline.prompt_policy import normalize_prompt  # noqa: E402


CLIENT_CONFIG = Config(
    connect_timeout=30,
    read_timeout=180,
    retries={"max_attempts": 10, "mode": "standard"},
)


def _read_config(
    client, key: str, local_path: Path | None = None
) -> tuple[dict[str, object], list[dict[str, object]]]:
    head = client.head_object(Bucket=BUCKET, Key=key)
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"version identity is absent: {key}")
    if local_path is None:
        response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
        body = response["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
    else:
        payload = local_path.read_bytes()
        if len(payload) != int(head["ContentLength"]):
            raise ValueError(f"local config size differs from exact S3 object: {key}")
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise ValueError(f"config is not an array: {key}")
    return (
        {
            "key": key,
            "version_id": version_id,
            "etag": str(head.get("ETag", "")).strip('"'),
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        rows,
    )


def _digest_indices(indices: list[int]) -> str:
    return hashlib.sha256(
        ",".join(str(index) for index in indices).encode("ascii")
    ).hexdigest()


def _identity_digest(*values: str) -> bytes:
    digest = hashlib.sha256()
    for value in values:
        payload = value.encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.digest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--family", choices=tuple(FAMILY_BY_NAME))
    parser.add_argument("--config-file", type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.config_file is not None and args.family is None:
        parser.error("--config-file requires --family")
    if args.config_file is not None and args.config_dir is not None:
        parser.error("--config-file and --config-dir are mutually exclusive")
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    client = session.client("s3", config=CLIENT_CONFIG)

    family_reports = []
    total_rows = 0
    total_eligible = 0
    selected_families = (
        (FAMILY_BY_NAME[args.family],) if args.family is not None else FAMILIES
    )
    for family in selected_families:
        local_path = args.config_file
        if args.config_dir is not None:
            local_path = args.config_dir / f"{family.name}.json"
        config, rows = _read_config(client, family.config_key, local_path)
        if len(rows) != family.config_rows:
            raise ValueError(
                f"{family.name} row count differs: {len(rows)} != {family.config_rows}"
            )
        eligible_triples: set[bytes] = set()
        eligible_pairs: set[bytes] = set()
        source_groups: set[bytes] = set()
        exclusions: list[int] = []
        rules: Counter[str] = Counter()
        prefixes: Counter[str] = Counter()
        for index, row in enumerate(rows):
            if index and index % 25_000 == 0:
                print(
                    f"audited {family.name} config rows {index}/{len(rows)}",
                    file=sys.stderr,
                    flush=True,
                )
            if not isinstance(row, dict) or set(row) != {
                "src_video",
                "tar_video",
                "instruction_final_refine",
            }:
                raise ValueError(f"invalid {family.name} row schema at {index}")
            source = row["src_video"]
            target = row["tar_video"]
            raw = row["instruction_final_refine"]
            if not isinstance(source, str) or not isinstance(target, str) or not isinstance(raw, str):
                raise ValueError(f"non-string {family.name} row at {index}")
            if not valid_pair(family.name, source, target):
                raise ValueError(f"invalid {family.name} pair mapping at {index}")
            normalized = normalize_prompt(raw)
            if normalized is None:
                exclusions.append(index)
                continue
            prompt, rule = normalized
            triple = _identity_digest(source, target, prompt)
            if triple in eligible_triples:
                raise ValueError(f"duplicate eligible {family.name} triple at {index}")
            eligible_triples.add(triple)
            eligible_pairs.add(_identity_digest(source, target))
            source_groups.add(_identity_digest(PurePosixPath(source).stem))
            rules[rule] += 1
            prefixes[prompt.split(None, 1)[0]] += 1
        report = {
            "family": family.name,
            "config": config,
            "source_revision": SOURCE_REVISION,
            "rows": len(rows),
            "eligible_samples": len(eligible_triples),
            "eligible_unique_media_pairs": len(eligible_pairs),
            "eligible_source_groups": len(source_groups),
            "excluded_rows": len(exclusions),
            "excluded_indices_sha256": _digest_indices(exclusions),
            "prompt_rules": dict(sorted(rules.items())),
            "prompt_prefixes": dict(sorted(prefixes.items())),
        }
        family_reports.append(report)
        total_rows += len(rows)
        total_eligible += len(eligible_triples)
        del rows, eligible_triples, eligible_pairs, source_groups
        gc.collect()

    payload = {
        "schema_version": "task349-source-config-audit/1",
        "dataset": "HiDream-ai/ReCo-Data",
        "source_revision": SOURCE_REVISION,
        "family_order": [item.name for item in selected_families],
        "total_rows": total_rows,
        "total_eligible_samples": total_eligible,
        "families": family_reports,
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "total_rows": total_rows,
                    "total_eligible_samples": total_eligible,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
