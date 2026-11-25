"""Build the complete public-GT Waymo inventory after official gsutil copy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    OFFICIAL_GCS_BUCKET,
    OFFICIAL_GCS_PREFIX,
    SPLIT_SCOPE,
    WAYMO_RELEASE,
)
from src.pipeline.inventory import (
    INVENTORY_SCHEMA,
    inventory_digest,
    segment_id_from_object,
    sha256_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--uri-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    uris = [
        line.strip()
        for line in args.uri_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = sum(limit for _, limit in SPLIT_SCOPE)
    if len(uris) != expected or len(set(uris)) != expected:
        raise SystemExit(
            f"URI list must contain {expected} unique official objects"
        )
    if uris != sorted(uris[: SPLIT_SCOPE[0][1]]) + sorted(
        uris[SPLIT_SCOPE[0][1] :]
    ):
        raise SystemExit(
            "URI list must contain the complete sorted training block followed "
            "by the complete sorted validation block"
        )
    items = []
    cursor = 0
    for split, limit in SPLIT_SCOPE:
        prefix = f"gs://{OFFICIAL_GCS_BUCKET}/{OFFICIAL_GCS_PREFIX}/{split}/"
        for uri in uris[cursor : cursor + limit]:
            if not uri.startswith(prefix) or not uri.endswith(".tfrecord"):
                raise SystemExit(f"URI is outside frozen {split} scope: {uri}")
            object_name = uri.removeprefix(f"gs://{OFFICIAL_GCS_BUCKET}/")
            relative_path = Path("individual_files") / split / Path(object_name).name
            local = args.raw_root / relative_path
            if not local.is_file() or local.stat().st_size <= 0:
                raise SystemExit(f"missing downloaded TFRecord: {local}")
            items.append(
                {
                    "ordinal": len(items),
                    "split": split,
                    "object_name": object_name,
                    "relative_path": str(relative_path),
                    "size": local.stat().st_size,
                    "sha256": sha256_file(local),
                    "segment_id": segment_id_from_object(object_name),
                }
            )
        cursor += limit
    payload = {
        "schema_version": INVENTORY_SCHEMA,
        "dataset_release": WAYMO_RELEASE,
        "official_gcs_bucket": OFFICIAL_GCS_BUCKET,
        "official_gcs_prefix": OFFICIAL_GCS_PREFIX,
        "selection": [
            {"split": split, "first_n": limit} for split, limit in SPLIT_SCOPE
        ],
        "items": items,
        "inventory_sha256": "",
    }
    payload["inventory_sha256"] = inventory_digest(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"items": len(items), "inventory_sha256": payload["inventory_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
