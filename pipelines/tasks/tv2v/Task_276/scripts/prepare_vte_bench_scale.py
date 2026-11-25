#!/usr/bin/env python3
"""Materialize, validate, and seal all pinned VTE-Bench Synth rows."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.media import MediaEnvironmentError, validate_aligned_pair  # noqa: E402
from pipeline.vte_bench import (  # noqa: E402
    UrllibVTETransport,
    VTEContractError,
    download_selected_assets,
    load_vte_csv,
    scale_manifest_records,
    stratum_for,
    validate_scale_records,
)


def _canonical_jsonl(rows: tuple[dict[str, object], ...]) -> bytes:
    return b"".join(
        (
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for row in rows
    )


def _write_jsonl_pair(
    manifest_output: Path,
    manifest_rows: tuple[dict[str, object], ...],
    decision_output: Path,
    decision_rows: tuple[dict[str, object], ...],
) -> None:
    outputs = (
        (manifest_output, _canonical_jsonl(manifest_rows)),
        (decision_output, _canonical_jsonl(decision_rows)),
    )
    if manifest_output == decision_output or any(path.exists() for path, _ in outputs):
        raise VTEContractError("refusing to overwrite existing scale output")
    temporaries: list[Path] = []
    published: list[tuple[Path, tuple[int, int]]] = []
    try:
        for output, payload in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(
                prefix=f".{output.name}.", suffix=".partial", dir=output.parent
            )
            temporary = Path(name)
            temporaries.append(temporary)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        for (output, _), temporary in zip(outputs, temporaries):
            os.link(temporary, output)
            info = output.lstat()
            published.append((output, (info.st_dev, info.st_ino)))
    except FileExistsError as error:
        raise VTEContractError("refusing to overwrite existing scale output") from error
    except OSError as error:
        raise VTEContractError("unable to publish scale outputs") from error
    finally:
        if len(published) != len(outputs):
            for output, identity in published:
                try:
                    info = output.lstat()
                    if (info.st_dev, info.st_ino) == identity:
                        output.unlink()
                except FileNotFoundError:
                    pass
        for temporary in temporaries:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _ownership_journal(root: Path, before: dict[Path, tuple[int, int]], receipts):
    files: list[tuple[Path, tuple[int, int]]] = []
    directories: dict[Path, tuple[int, int]] = {}
    for receipt in receipts:
        for relative in (
            Path(receipt.logical_path),
            Path(receipt.logical_path + ".receipt.json"),
        ):
            if relative in before:
                continue
            path = root / relative
            info = path.lstat()
            files.append((relative, (info.st_dev, info.st_ino)))
            parent = relative.parent
            while parent != Path("."):
                if parent not in before and parent not in directories:
                    parent_info = (root / parent).lstat()
                    directories[parent] = (parent_info.st_dev, parent_info.st_ino)
                parent = parent.parent
    return files, sorted(
        directories.items(), key=lambda item: len(item[0].parts), reverse=True
    )


def _rollback_owned(root: Path, files, directories, *, remove_root: bool) -> None:
    for relative, identity in reversed(files):
        path = root / relative
        try:
            info = path.lstat()
            if (info.st_dev, info.st_ino) == identity:
                path.unlink()
        except FileNotFoundError:
            pass
    for relative, identity in directories:
        path = root / relative
        try:
            info = path.lstat()
            if (info.st_dev, info.st_ino) == identity:
                path.rmdir()
        except (FileNotFoundError, OSError):
            pass
    if remove_root:
        try:
            root.rmdir()
        except (FileNotFoundError, OSError):
            pass


def run_scale(
    *,
    csv_path: Path,
    download_root: Path,
    manifest_output: Path,
    decision_output: Path,
    transport,
    validator=validate_aligned_pair,
) -> dict[str, int]:
    if (
        manifest_output == decision_output
        or manifest_output.exists()
        or decision_output.exists()
    ):
        raise VTEContractError("refusing to overwrite existing scale output")
    root_existed = download_root.exists()
    before_entries = {
        path.relative_to(download_root): (path.lstat().st_dev, path.lstat().st_ino)
        for path in download_root.rglob("*")
    } if root_existed else {}
    staging_parent: Path | None = None
    work_root = download_root
    if not root_existed:
        download_root.parent.mkdir(parents=True, exist_ok=True)
        staging_parent = Path(
            tempfile.mkdtemp(
                prefix=f".{download_root.name}.", suffix=".scale-transaction", dir=download_root.parent
            )
        )
        work_root = staging_parent / "media"
    published_new_root = False
    owned_files = []
    owned_directories = []
    try:
        records = load_vte_csv(csv_path)
        cohort = tuple((record, stratum_for(record)) for record in records)
        receipts = download_selected_assets(cohort, work_root, transport)
        owned_files, owned_directories = _ownership_journal(
            work_root, before_entries, receipts
        )
        manifest_rows = scale_manifest_records(records, receipts)
        decisions = validate_scale_records(records, work_root, validator=validator)
        failed = tuple(
            row for row in decisions if row.get("result") != "PASS" or row.get("reason_codes")
        )
        if failed:
            raise VTEContractError(f"VTE scale media validation failed for {len(failed)} rows")

        decision_by_id = {row["source_id"]: row for row in decisions}
        enriched: list[dict[str, object]] = []
        for row in manifest_rows:
            decision = decision_by_id[row["source_id"]]
            receipt_hashes = (row["input_sha256"], row["target_sha256"], row["mask_sha256"])
            decision_hashes = (
                decision["input_sha256"],
                decision["target_sha256"],
                decision["mask_sha256"],
            )
            if receipt_hashes != decision_hashes:
                raise VTEContractError("PASS decision hashes do not match current receipt-bound bytes")
            enriched.append(
                row
                | {
                    "media": decision["media"],
                    "media_decision": decision,
                    "media_decision_digest": decision["decision_digest"],
                }
            )
        if staging_parent is not None:
            work_root.rename(download_root)
            published_new_root = True
        _write_jsonl_pair(manifest_output, tuple(enriched), decision_output, decisions)
        return {
            "records": len(enriched),
            "decisions": len(decisions),
            "downloaded_assets": len(receipts),
        }
    except Exception:
        rollback_root = download_root if published_new_root else work_root
        _rollback_owned(
            rollback_root,
            owned_files,
            owned_directories,
            remove_root=not root_existed,
        )
        raise
    finally:
        if staging_parent is not None:
            shutil.rmtree(staging_parent, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--decision-output", type=Path, required=True)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if not args.allow_download:
        parser.error("download mode requires explicit --allow-download")
    try:
        result = run_scale(
            csv_path=args.csv,
            download_root=args.download_root,
            manifest_output=args.manifest_output,
            decision_output=args.decision_output,
            transport=UrllibVTETransport(),
        )
    except MediaEnvironmentError as error:
        parser.error("BLOCKED: " + str(error))
    except VTEContractError as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
