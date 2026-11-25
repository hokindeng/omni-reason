#!/usr/bin/env python3
"""Prepare offline VTE metadata or an explicitly authorized guarded download."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import VTE_DEMO_COUNT  # noqa: E402
from pipeline.media import MediaEnvironmentError  # noqa: E402
from pipeline.vte_bench import (  # noqa: E402
    UrllibVTETransport,
    VTEContractError,
    download_selected_assets,
    downloaded_metadata_rows,
    load_vte_csv,
    metadata_rows,
    ranked_download_cohort,
    select_demo_records,
    validate_ranked_candidates,
    validated_metadata_rows,
)


def write_metadata_jsonl(output: Path, rows: tuple[dict[str, object], ...]) -> None:
    """Stream a manifest to a sibling temp file, then publish without overwrite."""
    if output.exists():
        raise VTEContractError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output)
    except FileExistsError as error:
        raise VTEContractError(f"refusing to overwrite existing output: {output}") from error
    except OSError as error:
        raise VTEContractError("unable to prepare metadata output") from error
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--validate-root", type=Path)
    parser.add_argument("--selection-output", type=Path)
    parser.add_argument("--download-root", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.validate_root is not None and (args.download_root is not None or args.allow_download):
        parser.error("--validate-root reads existing local media and cannot be combined with download options")
    if args.metadata_only and args.validate_root is not None:
        parser.error("--metadata-only cannot be combined with --validate-root")
    if args.validate_root is not None and args.selection_output is None:
        parser.error("--validate-root requires --selection-output")
    if args.validate_root is None and args.selection_output is not None:
        parser.error("--selection-output requires --validate-root")
    if not args.metadata_only and args.validate_root is None:
        if args.download_root is None:
            parser.error("download mode requires --download-root")
        if not args.allow_download:
            parser.error("download mode requires explicit --allow-download")
    try:
        records = load_vte_csv(args.csv)
        if args.validate_root is not None:
            validation = validate_ranked_candidates(records, args.validate_root)
            rows = validation.decision_records
            write_metadata_jsonl(args.output, rows)
            if validation.exhausted_strata:
                raise VTEContractError(
                    "no eligible same-stratum replacement for " + ", ".join(validation.exhausted_strata)
                )
            if len(validation.selected) != VTE_DEMO_COUNT:
                raise VTEContractError(f"selected demo count must equal {VTE_DEMO_COUNT}")
            selection_rows = validated_metadata_rows(validation, args.validate_root)
            write_metadata_jsonl(args.selection_output, selection_rows)
            print(json.dumps({"records": len(rows), "output": str(args.output)}, sort_keys=True))
            return
        selected = select_demo_records(records)
        if len(selected) != VTE_DEMO_COUNT:
            raise VTEContractError(f"selected demo count must equal {VTE_DEMO_COUNT}")
        rows = metadata_rows(selected)
        if not args.metadata_only:
            receipts = download_selected_assets(
                ranked_download_cohort(records), args.download_root, UrllibVTETransport()
            )
            selected_paths = {
                path
                for record, _ in selected
                for path in (record.input_path, record.target_path, record.mask_path)
            }
            selected_receipts = tuple(
                receipt for receipt in receipts if receipt.logical_path in selected_paths
            )
            if len(selected_receipts) != VTE_DEMO_COUNT * 3:
                raise VTEContractError("downloaded asset count is invalid")
            rows = downloaded_metadata_rows(selected, selected_receipts)
        write_metadata_jsonl(args.output, rows)
    except MediaEnvironmentError as error:
        parser.error("BLOCKED: " + str(error))
    except VTEContractError as error:
        parser.error(str(error))
    except (OSError, ValueError):
        parser.error("unable to prepare metadata output")
    print(json.dumps({"records": len(rows), "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
