#!/usr/bin/env python3
"""Independently audit a create-only Task320 Reference build."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.reference_contract import validate_reference_bundle  # noqa: E402
from build_reference_packages import REPOSITORIES  # noqa: E402


class ReferenceAuditError(RuntimeError):
    """The built Reference set differs from its declared immutable inputs."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference_root = args.reference_root.resolve()
    source_root = args.source_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {output}")
    summary_path = reference_root / "build-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != "task320-reference-build-summary/1":
        raise ReferenceAuditError("Reference build summary schema differs")
    if summary.get("status") != "PARTIAL_REFERENCE_SET_COMPLETE":
        raise ReferenceAuditError("partial Reference build status differs")
    if summary.get("intentionally_unavailable") != [
        "hand-only/rh5dg2",
        "hand-arm/ur5-rh5dg2",
    ]:
        raise ReferenceAuditError("unavailable Reference identities differ")

    manifest_paths = sorted(reference_root.glob("*/*/embodiment.json"))
    bundle_ids = [path.parent.relative_to(reference_root).as_posix() for path in manifest_paths]
    declared = summary.get("bundles")
    if not isinstance(declared, list):
        raise ReferenceAuditError("Reference build bundles are missing")
    declared_by_id = {item["embodiment_id"]: item for item in declared}
    if len(declared_by_id) != len(declared) or sorted(declared_by_id) != bundle_ids:
        raise ReferenceAuditError("Reference bundle set differs from build summary")
    if summary.get("bundle_count") != len(bundle_ids):
        raise ReferenceAuditError("Reference bundle count differs")

    used_sources: set[tuple[str, str]] = set()
    declared_source_terms: set[
        tuple[str, str, str, str, str, str, str]
    ] = set()
    bundle_audits: list[dict[str, Any]] = []
    for embodiment_id, manifest_path in zip(bundle_ids, manifest_paths):
        bundle_root = manifest_path.parent
        manifest = validate_reference_bundle(bundle_root, embodiment_id)
        assets = manifest["assets"]
        observed = {
            "embodiment_id": embodiment_id,
            "asset_count": len(assets),
            "bytes": sum(int(asset["bytes"]) for asset in assets),
            "manifest_sha256": sha256_path(manifest_path),
        }
        if observed != declared_by_id[embodiment_id]:
            raise ReferenceAuditError(f"bundle summary identity differs: {embodiment_id}")
        for source in manifest["sources"]:
            used_sources.add((source["repository"], source["revision"]))
            if source["license"] == "NOASSERTION" and (
                source.get("role") != "visual-identity-render"
                or source.get("authorization")
                != "private-internal-only; no public or downstream distribution"
            ):
                raise ReferenceAuditError(
                    f"unbounded NOASSERTION source: {embodiment_id}"
                )
            if "license_repository" in source:
                used_sources.add(
                    (source["license_repository"], source["license_revision"])
                )
            declared_source_terms.add(
                (
                    str(source.get("role", "")),
                    source["repository"],
                    source["revision"],
                    source["license"],
                    source.get("license_path", ""),
                    source.get("license_repository", ""),
                    source.get("license_revision", ""),
                )
            )
        bundle_audits.append(observed)

    configured_sources = {
        (spec["repository"], spec["revision"]): (name, spec)
        for name, spec in REPOSITORIES.items()
    }
    if not used_sources.issubset(configured_sources):
        raise ReferenceAuditError("Reference manifest includes an unpinned source")
    source_audits: list[dict[str, str]] = []
    for repository, revision in sorted(used_sources):
        name, spec = configured_sources[(repository, revision)]
        repository_root = (source_root / spec["directory"]).resolve()
        if git_output(repository_root, "rev-parse", "HEAD") != revision:
            raise ReferenceAuditError(f"source revision differs: {name}")
        if git_output(repository_root, "status", "--porcelain", "--untracked-files=no"):
            raise ReferenceAuditError(f"source has tracked modifications: {name}")
        source_audits.append(
            {
                "name": name,
                "repository": repository,
                "revision": revision,
            }
        )

    inventory: list[dict[str, Any]] = []
    for path in sorted(reference_root.rglob("*")):
        if path.is_symlink():
            raise ReferenceAuditError(f"Reference build contains a symlink: {path}")
        if path.is_file():
            inventory.append(
                {
                    "path": path.relative_to(reference_root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_path(path),
                }
            )
    inventory_json = json.dumps(
        inventory, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    license_inventory = [
        item
        for item in inventory
        if "licenses" in Path(item["path"]).parts
    ]
    license_inventory_json = json.dumps(
        license_inventory, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    audit = {
        "schema_version": "task320-reference-independent-audit/1",
        "status": "PASS_PARTIAL_REFERENCE_SET",
        "reference_root": str(reference_root),
        "build_summary_sha256": sha256_path(summary_path),
        "bundle_count": len(bundle_ids),
        "bundle_audits": bundle_audits,
        "intentionally_unavailable": summary["intentionally_unavailable"],
        "source_count": len(source_audits),
        "source_audits": source_audits,
        "declared_source_terms": [
            {
                "role": role,
                "repository": repository,
                "revision": revision,
                "license": license_name,
                "license_path": license_path,
                **(
                    {
                        "license_repository": license_repository,
                        "license_revision": license_revision,
                    }
                    if license_repository
                    else {}
                ),
            }
            for (
                role,
                repository,
                revision,
                license_name,
                license_path,
                license_repository,
                license_revision,
            ) in sorted(declared_source_terms)
        ],
        "license_file_count": len(license_inventory),
        "license_bytes": sum(int(item["bytes"]) for item in license_inventory),
        "license_inventory_sha256": hashlib.sha256(license_inventory_json).hexdigest(),
        "aggregate_file_count": len(inventory),
        "aggregate_bytes": sum(int(item["bytes"]) for item in inventory),
        "aggregate_inventory_sha256": hashlib.sha256(inventory_json).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
